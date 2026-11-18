// Persistent packet-level worker for ns-3.45; see ../build.py for two explicit hooks.
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"
#include "ns3/propagation-module.h"
#include "ns3/spectrum-module.h"
#include "ns3/wifi-module.h"
#include "lim-build-id.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace ns3;

struct Device {
    int id, channel; double power, rate=0; bool active=false;
    Ptr<Node> node; Ptr<WifiNetDevice> wifi;
    int requested=-1; uint64_t requestVersion=0, delivered=0, offered=0, dropped=0;
    double creditDl=0, creditUl=0; uint64_t queueDl=0, queueUl=0, txDelivered=0;
};
struct Sample { double sinr=0; int64_t time=-1; uint64_t count=0; };
static std::vector<Device> aps, stas;
static std::map<int,size_t> ai, si;
static std::map<Mac48Address,size_t> apMac;
static std::vector<std::vector<Sample>> samples;
static Ptr<LogDistancePropagationLossModel> loss;
static Ptr<MultiModelSpectrumChannel> channel;
static int bandwidth=40, packetSize=1200, mcs=4;
static double cca=-82, ed=-62, noiseFigure=7, downlink=.5, exponent=2,
              referenceLoss=46.75, maxAge=.1;
static uint64_t phyDrops=0;
static int64_t logicalTime=0;

// Packet tags carry accounting identifiers only; payload byte size is unchanged.
class FlowTag : public Tag {
public:
    uint32_t sta=0, transmitter=0; bool fromAp=false;
    static TypeId GetTypeId() { static TypeId t=TypeId("ns3::LimFlowTag").SetParent<Tag>().AddConstructor<FlowTag>(); return t; }
    TypeId GetInstanceTypeId() const override { return GetTypeId(); }
    uint32_t GetSerializedSize() const override { return 9; }
    void Serialize(TagBuffer b) const override { b.WriteU32(sta);b.WriteU32(transmitter);b.WriteU8(fromAp); }
    void Deserialize(TagBuffer b) override { sta=b.ReadU32();transmitter=b.ReadU32();fromAp=b.ReadU8(); }
    void Print(std::ostream& s) const override { s<<sta; }
};

static int Actual(const Device& s) {
    if (!s.active || s.requested<0 || s.wifi->GetPhy()->IsStateOff()) return -1;
    auto mac=DynamicCast<StaWifiMac>(s.wifi->GetMac());
    if (!mac->IsAssociated()) return -1;
    auto it=apMac.find(mac->GetBssid(0));
    return it!=apMac.end() && aps[it->second].active ? aps[it->second].id : -1;
}
static bool Receive(Ptr<NetDevice>, Ptr<const Packet> p, uint16_t protocol, const Address&) {
    FlowTag tag;
    if (protocol==0x88b5 && p->PeekPacketTag(tag) && si.count(tag.sta)) {
        stas[si.at(tag.sta)].delivered+=p->GetSize();
        if(tag.fromAp) aps.at(ai.at(tag.transmitter)).txDelivered+=p->GetSize();
        else stas.at(si.at(tag.transmitter)).txDelivered+=p->GetSize();
    }
    return true;
}
static void RxSample(size_t sta, Ptr<const Packet> packet, double signal, double noise) {
    if (!std::isfinite(signal) || !std::isfinite(noise)) return;
    WifiMacHeader header;
    if (!packet->PeekHeader(header) || !(header.IsData() || header.IsMgt())) return;
    auto it=apMac.find(header.GetAddr2());
    if (it==apMac.end()) return;
    auto& sample=samples[it->second][sta];
    sample.sinr=signal-noise; sample.time=Simulator::Now().GetNanoSeconds(); ++sample.count;
}
static void RxDrop(Ptr<const Packet>, WifiPhyRxfailureReason) { ++phyDrops; }
static Ptr<MobilityModel> Mobility(const Device& d) { return d.node->GetObject<MobilityModel>(); }
static double Power(const Device& tx, const Device& rx) {
    return loss->CalcRxPower(tx.power, Mobility(tx), Mobility(rx));
}
static double Mw(double dbm) { return std::pow(10., dbm/10.); }

static void Snapshot() {
    const auto now=Simulator::Now().GetNanoSeconds();
    std::cout<<std::setprecision(17)<<"{\"protocol\":1,\"time_ns\":"<<now<<",\"ap_ids\":[";
    for(size_t a=0;a<aps.size();++a) { if(a)std::cout<<',';std::cout<<aps[a].id; }
    std::cout<<"],\"sta_ids\":[";
    for(size_t s=0;s<stas.size();++s) { if(s)std::cout<<',';std::cout<<stas[s].id; }
    std::cout<<"],\"actual_ap_ids\":[";
    for(size_t s=0;s<stas.size();++s) { if(s)std::cout<<',';std::cout<<Actual(stas[s]); }
    std::cout<<"],\"delivered_bytes\":[";
    for(size_t s=0;s<stas.size();++s) { if(s)std::cout<<',';std::cout<<stas[s].delivered; }
    std::cout<<"],\"offered_bytes\":[";
    for(size_t s=0;s<stas.size();++s) { if(s)std::cout<<',';std::cout<<stas[s].offered; }
    std::cout<<"],\"application_queue_bytes\":[";
    for(size_t s=0;s<stas.size();++s) { if(s)std::cout<<',';std::cout<<(stas[s].queueDl+stas[s].queueUl)*packetSize; }
    std::cout<<"],\"application_dropped_bytes\":[";
    for(size_t s=0;s<stas.size();++s) { if(s)std::cout<<',';std::cout<<stas[s].dropped; }
    std::cout<<"],\"phy_drops\":"<<phyDrops<<",\"links\":[";
    bool comma=false;
    for(size_t a=0;a<aps.size();++a) for(size_t s=0;s<stas.size();++s) {
        if(comma)std::cout<<',';
        comma=true;
        const auto& ap=aps[a];const auto& sta=stas[s];const auto& sample=samples[a][s];
        double power=Power(ap,sta);
        double interference=Mw(-174+10*std::log10(bandwidth*1e6)+noiseFigure);
        // Counterfactual candidate-link estimate: received power from the SAME
        // ns-3 loss model and currently transmitting co-channel devices.
        // Actual spectral decoding/interference remains owned by SpectrumWifiPhy.
        for(size_t j=0;j<aps.size();++j)
            if(j!=a && aps[j].active && aps[j].channel==ap.channel && aps[j].wifi->GetPhy()->IsStateTx())
                interference+=Mw(Power(aps[j],sta));
        for(size_t j=0;j<stas.size();++j)
            if(j!=s && stas[j].active && stas[j].wifi->GetPhy()->GetChannelNumber()==ap.channel && stas[j].wifi->GetPhy()->IsStateTx())
                interference+=Mw(Power(stas[j],sta));
        double estimate=power-10*std::log10(interference);
        bool measured=sample.time>=0 && now-sample.time<=Seconds(maxAge).GetNanoSeconds()
                      && ap.active && sta.active;
        std::cout<<"{\"rx_dbm\":"<<power<<",\"sinr_db\":"<<(measured?sample.sinr:estimate)
                 <<",\"estimate_sinr_db\":"<<estimate<<",\"measured\":"<<(measured?"true":"false")
                 <<",\"sample_time_ns\":"<<sample.time<<",\"sample_count\":"<<sample.count<<'}';
    }
    std::cout<<"],\"tx_delivered_bytes\":[";
    for(size_t i=0;i<aps.size()+stas.size();++i) {
        if(i)std::cout<<',';
        std::cout<<(i<aps.size()?aps[i].txDelivered:stas[i-aps.size()].txDelivered);
    }
    std::cout<<"],\"device_interference_dbm\":[";
    for(size_t i=0;i<aps.size()+stas.size();++i) {
        if(i)std::cout<<',';
        const bool isAp=i<aps.size();const auto& rx=isAp?aps[i]:stas[i-aps.size()];
        int owner=isAp?rx.id:Actual(rx);double interference=0;
        for(const auto& tx:aps)
            if(tx.active && tx.id!=owner && &tx!=&rx && tx.channel==rx.wifi->GetPhy()->GetChannelNumber()
               && tx.wifi->GetPhy()->IsStateTx())interference+=Mw(Power(tx,rx));
        for(const auto& tx:stas)
            if(tx.active && Actual(tx)!=owner && &tx!=&rx
               && tx.wifi->GetPhy()->GetChannelNumber()==rx.wifi->GetPhy()->GetChannelNumber()
               && tx.wifi->GetPhy()->IsStateTx())interference+=Mw(Power(tx,rx));
        std::cout<<10*std::log10(std::max(interference,1e-11));
    }
    std::cout<<"]}"<<std::endl;
}

static void FlushStationQueues(Ptr<StaWifiMac> mac) {
    // Queued MPDUs contain the old receiver/BSSID. A channel switch resets its
    // capabilities in ns-3.45, so these frames must not survive into the new BSS.
    // Use the same queue-discard path as Txop::NotifyOff; do not disable aggregation.
    if(auto txop=mac->GetTxop()) txop->GetWifiMacQueue()->Flush();
    for(auto ac:{AC_VO,AC_VI,AC_BE,AC_BK})
        if(auto txop=mac->GetQosTxop(ac)) txop->GetWifiMacQueue()->Flush();
}
static void StationDisassociated(Ptr<StaWifiMac> mac,Mac48Address) {
    FlushStationQueues(mac);
}
static void FinishAssociation(int sid,int aid,uint64_t generation) {
    auto& s=stas.at(si.at(sid));
    if(!s.active || s.requested!=aid || s.requestVersion!=generation) return;
    auto phy=s.wifi->GetPhy();
    if(phy->GetChannelNumber()!=aps.at(ai.at(aid)).channel || phy->IsStateSwitching() || phy->IsStateTx()) {
        // Channel changes can be deferred until a current transmission ends.
        Simulator::Schedule(std::max(phy->GetDelayUntilIdle(),MicroSeconds(1))+NanoSeconds(1),
                            &FinishAssociation,sid,aid,generation);
        return;
    }
    DynamicCast<StaWifiMac>(s.wifi->GetMac())->RapsovaReassociate(Ssid("lim-ap-"+std::to_string(aid)));
}
static void RequestAssociation(int sid,int aid) {
    auto& sta=stas.at(si.at(sid));
    if (sta.requested==aid) return;
    auto mac=DynamicCast<StaWifiMac>(sta.wifi->GetMac());
    FlushStationQueues(mac);
    sta.requested=aid;const auto generation=++sta.requestVersion;
    if(aid<0) { sta.wifi->GetPhy()->SetOffMode(); return; }
    auto& ap=aps.at(ai.at(aid));
    if(!sta.active || !ap.active) return;
    mac->SetSsid(Ssid("lim-ap-"+std::to_string(aid)));
    sta.wifi->GetPhy()->ResumeFromOff();
    if(sta.wifi->GetPhy()->GetChannelNumber()!=ap.channel)
        sta.wifi->GetPhy()->SetOperatingChannel(WifiPhy::ChannelTuple{
            static_cast<uint8_t>(ap.channel),static_cast<uint16_t>(bandwidth),WIFI_PHY_BAND_5GHZ,0});
    Simulator::Schedule(NanoSeconds(1),&FinishAssociation,sid,aid,generation);
}
static void ApplyReplayEvent(std::string text) {
    std::istringstream input(text);std::string type;input>>type;
    if(type=="MOVE") { int id;double x,y;input>>id>>x>>y;Mobility(stas.at(si.at(id)))->SetPosition(Vector(x,y,0)); }
    else if(type=="RATE") { int id;double rate;input>>id>>rate;stas.at(si.at(id)).rate=rate; }
    else if(type=="ACTIVE") {
        std::string kind;int id,on;input>>kind>>id>>on;
        auto& d=kind=="AP"?aps.at(ai.at(id)):stas.at(si.at(id));d.active=on;
        if(on) d.wifi->GetPhy()->ResumeFromOff(); else d.wifi->GetPhy()->SetOffMode();
        if(kind=="STA") {
            if(!on) { d.dropped+=(d.queueDl+d.queueUl)*packetSize;d.queueDl=d.queueUl=0; }
            int old=d.requested;d.requested=-1;if(on && old>=0)RequestAssociation(id,old);
        } else if(on) {
            // A request made while this AP was off must start its handshake now.
            for(auto& s:stas) if(s.active && s.requested==id) {
                s.requested=-1;RequestAssociation(s.id,id);
            }
        }
    } else throw std::runtime_error("Unknown replay event");
}
static void TrafficTick() {
    // Deterministic 1 ms offered-traffic clock, independent of decisions.
    for(auto& s:stas) if(s.active) {
        double bytes=s.rate*1e6*.001/8.;
        s.creditDl+=bytes*downlink;s.creditUl+=bytes*(1-downlink);
        auto arrivals=[&s](double& credit,uint64_t& queued) {
            auto packets=static_cast<uint64_t>(credit/packetSize);credit-=packets*packetSize;
            s.offered+=packets*packetSize;queued+=packets;
            if(queued>1000) {s.dropped+=(queued-1000)*packetSize;queued=1000;}
        };
        arrivals(s.creditDl,s.queueDl);arrivals(s.creditUl,s.queueUl);
        int aid=Actual(s);if(aid<0 || aid!=s.requested)continue;
        auto& ap=aps.at(ai.at(aid));
        auto send=[&s](Device& tx,Device& rx,uint64_t& queued,bool fromAp) {
            while(queued) {
                auto packet=Create<Packet>(packetSize);FlowTag tag;tag.sta=s.id;
                tag.transmitter=tx.id;tag.fromAp=fromAp;packet->AddPacketTag(tag);
                bool accepted=tx.wifi->Send(packet,rx.wifi->GetAddress(),0x88b5);
                --queued;if(!accepted)s.dropped+=packetSize;
            }
        };
        send(ap,s,s.queueDl,true);send(s,ap,s.queueUl,false);
    }
    Simulator::Schedule(MilliSeconds(1),&TrafficTick);
}
static void Install(Device& d,bool ap) {
    d.node=CreateObject<Node>();auto mobility=CreateObject<ConstantPositionMobilityModel>();d.node->AggregateObject(mobility);
    WifiHelper wifi;wifi.SetStandard(WIFI_STANDARD_80211be);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager","DataMode",StringValue("EhtMcs"+std::to_string(mcs)),
                                 "ControlMode",StringValue("OfdmRate6Mbps"));
    SpectrumWifiPhyHelper phy;phy.SetChannel(channel);
    phy.Set("ChannelSettings",StringValue("{"+std::to_string(d.channel)+", "+std::to_string(bandwidth)+", BAND_5GHZ, 0}"));
    phy.Set("TxPowerStart",DoubleValue(d.power));phy.Set("TxPowerEnd",DoubleValue(d.power));
    phy.Set("CcaSensitivity",DoubleValue(cca));phy.Set("CcaEdThreshold",DoubleValue(ed));
    phy.Set("RxNoiseFigure",DoubleValue(noiseFigure));
    WifiMacHelper mac;
    if(ap) mac.SetType("ns3::ApWifiMac","Ssid",SsidValue(Ssid("lim-ap-"+std::to_string(d.id))),
                       "EnableBeaconJitter",BooleanValue(false));
    else mac.SetType("ns3::StaWifiMac","Ssid",SsidValue(Ssid("lim-unassigned")),"ActiveProbing",BooleanValue(true));
    d.wifi=DynamicCast<WifiNetDevice>(wifi.Install(phy,mac,d.node).Get(0));
    if(!ap) {
        auto staMac=DynamicCast<StaWifiMac>(d.wifi->GetMac());
        staMac->TraceConnectWithoutContext("DeAssoc",MakeBoundCallback(&StationDisassociated,staMac));
    }
    d.wifi->SetReceiveCallback(MakeCallback(&Receive));
    d.wifi->GetPhy()->TraceConnectWithoutContext("PhyRxDrop",MakeCallback(&RxDrop));
}
static void Advance(int64_t target) {
    if(target<logicalTime)throw std::runtime_error("Time moved backwards");
    Simulator::Stop(NanoSeconds(target)-Simulator::Now());Simulator::Run();logicalTime=target;Snapshot();
}
int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="--self-check") {
        std::cout<<"{\"protocol\":1,\"ns3_version\":\"3.45\",\"worker_sha256\":\""<<LIM_WORKER_SHA256<<"\"}"<<std::endl;return 0;
    }
    try {
        std::string line;std::vector<std::pair<int64_t,std::string>> events;
        while(std::getline(std::cin,line)) {
            std::istringstream input(line);std::string type;input>>type;
            if(type=="CONFIG") {
                int version;uint32_t seed;
                input>>version>>seed>>bandwidth>>cca>>ed>>noiseFigure>>packetSize>>downlink>>exponent>>referenceLoss>>maxAge>>mcs;
                if(version!=1 || !input)throw std::runtime_error("Invalid CONFIG");
                RngSeedManager::SetSeed(seed);RngSeedManager::SetRun(1);
                loss=CreateObject<LogDistancePropagationLossModel>();loss->SetPathLossExponent(exponent);loss->SetReference(1.,referenceLoss);
                channel=CreateObject<MultiModelSpectrumChannel>();channel->AddPropagationLossModel(loss);
                channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
            } else if(type=="AP" || type=="STA") {
                Device d;double x,y;
                if(type=="AP") input>>d.id>>d.channel>>d.power>>x>>y;
                else {input>>d.id>>d.power>>x>>y;d.channel=aps.empty()?38:aps.front().channel;}
                if(!input || !channel)throw std::runtime_error("Invalid device definition");
                Install(d,type=="AP");Mobility(d)->SetPosition(Vector(x,y,0));
                if(type=="AP") {ai[d.id]=aps.size();apMac[Mac48Address::ConvertFrom(d.wifi->GetAddress())]=aps.size();aps.push_back(d);}
                else {si[d.id]=stas.size();stas.push_back(d);}
            } else if(type=="EVENT") {
                int64_t time;input>>time;std::string event;std::getline(input,event);events.emplace_back(time,event);
            } else if(type=="END") break;
            else throw std::runtime_error("Unknown manifest record");
        }
        samples.resize(aps.size(),std::vector<Sample>(stas.size()));
        for(size_t s=0;s<stas.size();++s)
            stas[s].wifi->GetPhy()->m_rapsovaRxTrace.ConnectWithoutContext(MakeBoundCallback(&RxSample,s));
        for(auto& d:aps)d.wifi->GetPhy()->SetOffMode();
        for(auto& d:stas)d.wifi->GetPhy()->SetOffMode();
        for(const auto& [time,text]:events)Simulator::Schedule(NanoSeconds(time),&ApplyReplayEvent,text);
        Simulator::Schedule(MilliSeconds(1),&TrafficTick);Advance(0);
        while(std::getline(std::cin,line)) {
            std::istringstream input(line);std::string type;input>>type;
            if(type=="ADVANCE") {int64_t target;input>>target;Advance(target);}
            else if(type=="SET") {
                size_t count;input>>count;for(size_t i=0;i<count;++i){int s,a;input>>s>>a;RequestAssociation(s,a);}
                if(!input)throw std::runtime_error("Invalid SET");
                std::cout<<"{\"ok\":true}"<<std::endl;
            } else if(type=="CCA") {
                size_t count;input>>count;
                for(size_t i=0;i<count;++i) {
                    std::string kind;int id;double value;input>>kind>>id>>value;
                    if(!input || !std::isfinite(value) || value < -110 || value > -10
                       || (kind!="AP" && kind!="STA"))throw std::runtime_error("Invalid CCA");
                    auto& d=kind=="AP"?aps.at(ai.at(id)):stas.at(si.at(id));
                    // Control Wi-Fi signal sensing; retain independent -62 dBm energy detection.
                    d.wifi->GetPhy()->SetAttribute("CcaSensitivity",DoubleValue(value));
                }
                std::cout<<"{\"ok\":true}"<<std::endl;
            } else if(type=="CLOSE")break;
            else throw std::runtime_error("Unknown command");
        }
        Simulator::Destroy();return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<std::endl;Simulator::Destroy();return 2;
    }
}

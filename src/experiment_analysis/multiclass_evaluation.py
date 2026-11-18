"""Frozen QDB/channel models in one shared, interacting multi-cluster test network."""
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from functools import partial

import numpy as np
import torch
from tqdm.auto import tqdm

from architectures import class_architectures
from cluster_environment import Cluster_Environment
from network_evaluation import _frozen_agent, _network_metrics, _cluster_fairness
from ns3_backend.client import Session, check_runtime
from ns3_backend.environment import Ns3ClusterEnvironment, sync_node_graph
from ns3_backend.scenario import prepare_scenario, demands_at, ns_time
from response_timing import class_response_time, regular_grid_times, is_grid_time
from spatial_reuse_dqn.network_environment import NetworkSREnvironment
from spatial_reuse_dqn.scheduling import ap_channel
from experiment_pipeline import Generate
from .coexistence_sr import FrozenPacketSR, PacketRadioHistory, apply_fixed_background
from spatial_reuse_dqn.participation import sr_participation_enabled
from spatial_reuse_dqn.model_cache import cached_evaluation_view
from .transfer_learning import _seeded

fixed_mobile_cluster = partial(Generate, protocol='fixed_cluster')


def make_evaluation_network(params, *, duration=10., seed=1042):
    """One fixed-membership cluster per RAPSOVA class, all active, jointly simulated.

    Geometry and individual mobility rectangles use the existing toy factory.
    All clusters share the same area and radio, including inter-cluster interference.
    AP channel labels are balanced across all configured SR classes.
    """
    if not np.isfinite(duration) or duration <= 0 or not is_grid_time(duration,params['time_step']):
        raise ValueError('Use a positive duration containing whole base slots')
    stas, aps, clusters = [], [], {}
    with _seeded(seed):
        for pair in class_architectures(params):
            env,_ = fixed_mobile_cluster(params,0,*pair,beta=params['beta'],evaluation_duration=duration)
            sta_ids,ap_ids = [],[]
            for sta in env.stas:
                sta.sta_id = len(stas)
                sta_ids.append(sta.sta_id);stas.append(sta)
            for ap in env.aps:
                ap.ap_id = len(aps)
                ap.cluster_membership_history = {0:pair}
                ap_ids.append(ap.ap_id);aps.append(ap)
            clusters[pair] = {'sta_ids':sta_ids,'ap_ids':ap_ids,
                              'response_time':class_response_time(params,*pair)}
        channels = list(params['channel_freqs'])
        labels = np.resize(channels,len(aps))
        np.random.shuffle(labels)
        for ap,ch in zip(aps,labels):
            ap.central_freq = params['channel_freqs'][int(ch)]
    return prepare_scenario({'STAs':stas,'APs':aps,'clusters':clusters,
        'simulation_params':deepcopy(params),'generated_duration':float(duration),
        'experiment_seed':seed},seed)


class FrozenChannels:
    def __init__(self, result, params, *, policy=None, cache_dir=None):
        result, self.policy_source = (cached_evaluation_view(result, params, cache_dir=cache_dir)
                                     if policy is None else policy)
        self.enabled = self.policy_source is not None or sr_participation_enabled(result)
        self.policies = {ch:FrozenPacketSR(state,result['sr_agent_config'],result['sr_cca_values'])
                         for ch,state in result['sr_global_models'].items() if self.enabled}
        self.participation = result.get('sr_participation')
        expected = (set(self.participation['channels']) if self.participation is not None and 'channels' in self.participation
                    else {self.participation['channel']} if self.participation is not None
                    else set(params['channel_freqs']))
        if self.policy_source is not None:
            expected = {38}
        if self.enabled and set(self.policies) != expected:
            raise ValueError('Committed SR models must cover every configured channel')
        self.participants = (set(self.participation['eligible_ap_ids'])
                             if self.participation is not None else None)
        if not self.enabled:
            self.participants = set()
        self.previous_fixed = set()
        self.initial_cca_dbm = result.get('initial_cca_dbm', -82.)
        self.radio = PacketRadioHistory(result['sr_agent_config'].observation_dim,params['sr_time_step'])
        self.values = result['sr_cca_values']
        self.visits, self.thresholds, self.history = defaultdict(int),{},[]
        self.params = params

    def step(self,t,stas,aps,radio,session=None):
        if not self.enabled:
            self.previous_fixed = apply_fixed_background(
                self.thresholds, stas, aps, set(), self.params['fixed_cca_dbm'], self.previous_fixed)
            if session is not None:
                session.set_cca(self.thresholds)
            return
        if session is not None:
            self.radio.session = session
            if t > 0:
                self.radio.update_observations()
            radio = self.radio
        selected = []
        if self.policy_source is not None:
            self.participants = {ap.ap_id for ap in aps if ap_channel(ap, self.params) == 38}
        if self.participants is not None:
            self.previous_fixed = apply_fixed_background(
                self.thresholds, stas, aps, self.participants,
                self.params['fixed_cca_dbm'], self.previous_fixed)
        for ap in aps:
            if self.participants is not None and ap.ap_id not in self.participants:
                continue
            devices = [('ap',ap.ap_id)]+[('sta',s.sta_id) for s in stas if s.connected_ap is ap]
            key = devices[self.visits[ap.ap_id] % len(devices)]
            self.visits[ap.ap_id] += 1
            channel = ap_channel(ap,self.params)
            agent = self.policies[channel].agent
            action = agent.select_action(radio.observation(key),explore=False)
            self.thresholds[key] = self.values[action]
            selected.append((channel,key,action))
        if session is not None:
            thresholds = self.thresholds
            if self.participants is not None:
                keys = [('ap', a.ap_id) for a in aps] + [('sta', s.sta_id) for s in stas]
                thresholds = {key: self.thresholds.get(key, self.initial_cca_dbm) for key in keys}
            session.set_cca(thresholds)
        self.history.append({'time':float(t),'decisions':selected})


def evaluate_network(result, network, params, *, seed=1042, progress=True, sr_cache_dir=None):
    """Same metric formulas as Experiment 2, aggregated across the entire network."""
    if getattr(result['qdb'],'approximate_rewards',True):
        raise ValueError('Evaluation requires a QDB from true training')
    backend = params.get('radio_backend')
    if backend not in ('python','ns3'):
        raise ValueError('Evaluation backend must be python or ns3')
    native = backend=='ns3'
    scenario = deepcopy(network)
    scenario['simulation_params'] = deepcopy(params)
    dt, duration = params['time_step'],scenario['generated_duration']
    if not np.isclose(dt,params['sr_time_step']) or not is_grid_time(duration,dt):
        raise ValueError('Evaluation requires complete, shared base/SR slots')
    stas,aps = scenario['STAs'],scenario['APs']
    by_sta,by_ap = {s.sta_id:s for s in stas},{a.ap_id:a for a in aps}
    groups = [tuple(c['ap_ids']) for c in scenario['clusters'].values()]
    measurements = list(regular_grid_times(0.,duration,dt))
    measures = set(map(ns_time,measurements))
    due = defaultdict(list)
    for pair,cluster in scenario['clusters'].items():
        for t in regular_grid_times(0.,duration,cluster['response_time']):
            due[ns_time(t)].append(pair)
    stamps = sorted(measures | set(due) | {ns_time(duration)})
    capacities,rates,fairness,cluster_fairness,loads,delivered,counters,actions = [],[],[],[],[],[],[],[]
    class RecordedRadio(NetworkSREnvironment):
        def demands(self,t,active_stas):
            ids = [s.sta_id for s in active_stas]
            return dict(zip(ids,demands_at(scenario,ids,t)))
    if native:
        check_runtime(params)
    policy = cached_evaluation_view(result, params, cache_dir=sr_cache_dir)
    with _seeded(seed), torch.no_grad(), (Session(scenario,seed) if native else nullcontext()) as session:
        sr = FrozenChannels(result,params,policy=policy)
        radio = None if native else RecordedRadio(params,seed=seed,
            history_length=result['sr_agent_config'].observation_dim,
            downlink_fraction=params['ns3']['downlink_fraction'])
        environments,agents = {},{}
        for pair,c in scenario['clusters'].items():
            members = [by_sta[i] for i in c['sta_ids']],[by_ap[i] for i in c['ap_ids']]
            env = (Ns3ClusterEnvironment(*members,session,beta=params['beta']) if native
                   else Cluster_Environment(*members,beta=params['beta']))
            environments[pair] = env
            agents[pair] = _frozen_agent(env,pair,result['qdb'])
        whole = Ns3ClusterEnvironment(stas,aps,session,beta=params['beta']) if native else None
        pending = None
        for stamp in tqdm(stamps,desc='Frozen network evaluation',unit='it',disable=not progress,miniters=1):
            t = stamp/1e9
            if native:
                session.advance(t)
                sync_node_graph(stas,aps,session)
            elif pending is not None and stamp >= pending[0]:
                for sta in stas:
                    sta.python_interference_mw = pending[1]['link_interference_mw'].get(sta.sta_id,{})
                pending = None
            demand = demands_at(scenario,[s.sta_id for s in stas],t)
            demand_by_id = dict(zip([s.sta_id for s in stas],demand))
            selected,assignments = {},{}
            # All due native policies observe the same pre-action packet snapshot.
            for pair in due.get(stamp,[]):
                env,agent = environments[pair],agents[pair]
                state = env._get_state(t,required_rates=[demand_by_id[s.sta_id] for s in env.stas])
                action = (int(agent._search(agent._state_tensor(state))[0].item()) if agent.architecture=='AQL'
                          else agent.select_action(state,exploration=False))
                if native:
                    assignments.update(env.assignments(action))
                else:
                    env.set_action(action,t)
                selected[pair] = action
            if native and assignments:
                session.associate(assignments)
            if selected:
                actions.append({'time':t,'actions':selected})
            if stamp not in measures:
                continue
            sr.step(t,stas,aps,radio,session)
            if native:
                whole.sync(t)
                throughput = whole.get_theoretical_throughputs(t)
                ap_loads = whole.connection_matrix.T @ demand
                jain,per_cluster = _cluster_fairness([a.ap_id for a in aps],ap_loads,groups)
                counters.append(np.asarray(session.snapshot['delivered_bytes'],float))
            else:
                throughput,ap_loads,jain,per_cluster = _network_metrics(stas,aps,demand,t,ap_clusters=groups)
                row = radio.step(t,stas,aps,sr.thresholds)
                delivered.append([row['sta_rates_mbps'][s.sta_id] for s in stas])
                pending = (ns_time(t+dt),row)
            capacities.append(throughput);rates.append(demand);loads.append(ap_loads)
            fairness.append(jain);cluster_fairness.append(per_cluster)
        if native:
            counters.append(np.asarray(session.snapshot['delivered_bytes'],float))
            delivered = np.diff(np.stack(counters),axis=0)*8/(dt*1e6)
    return {'window_mean_throughput_mbps':float(np.mean(capacities)),
        'mean_jain_index':float(np.mean(fairness)), 'evaluation_times':np.asarray(measurements),
        'evaluation_sta_throughputs_mbps':np.asarray(capacities),
        'evaluation_required_rates_mbps':np.asarray(rates),
        'evaluation_jain_indices':np.asarray(fairness), 'cluster_jain_indices':cluster_fairness,
        'evaluation_ap_demand_loads_mbps':np.asarray(loads),
        'inference_history':actions,'sr_inference_history':sr.history,
        'sr_policy_source':deepcopy(sr.policy_source),
        'evaluation_start_time':0.,'evaluation_end_time':duration,'radio_backend':backend,
        'packet_delivery':{'mean_delivered_throughput_per_sta_mbps':float(np.mean(delivered)),
                           'sta_delivered_throughputs_mbps':np.asarray(delivered),
                           'delivery_model':'ns3_packets' if native else 'slotted_approximation'}}

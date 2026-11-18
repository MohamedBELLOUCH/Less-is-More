"""Small deterministic fixtures only; no scenario generation or experiment training."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from architectures import class_architectures
from nodes import AP
from python_radio import configure_python_radio
from qdb import QDBMS
from ns3_backend.scenario import prepare_scenario
from ns3_backend.experiment import simulate_mdp_classes
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from experiment_analysis.multiclass import load_parameters,threshold_design,MultiClassSRController
from experiment_analysis.multiclass_evaluation import evaluate_network, make_evaluation_network
from experiment_analysis.delivered_throughput import normalize_radar_metrics

ROOT = Path(__file__).resolve().parents[1]


class Station:
    def __init__(self,i):
        self.sta_id=i; self.data_rates=[10.]; self.max_tx_power=20.
        self.arrival_time=0.; self.sojourn_period=np.inf
        self.connected_ap=None; self.association_history=[]
    def get_position(self,t): return np.array([self.sta_id+1.,1.])
    def is_active(self,t): return True
    def get_data_rate(self,t): return 10.
    def assign_to_ap(self,ap,t):
        if self.connected_ap is not None:
            self.connected_ap.connected_stas.remove(self)
        self.connected_ap=ap
        if ap is not None: ap.connected_stas.append(self)
        self.association_history.append([t,ap])


class FakeSession:
    instances=[]
    def __init__(self,scenario,seed):
        self.scenario=scenario;self.runtime={'fixture':True};self.time=0.
        self.ap_ids=[a.ap_id for a in scenario['APs']];self.sta_ids=[s.sta_id for s in scenario['STAs']]
        self.ap_index={a:i for i,a in enumerate(self.ap_ids)};self.sta_index={s:i for i,s in enumerate(self.sta_ids)}
        self.actual=[-1]*len(self.sta_ids);self.pending={};self.cca_calls=[];self.advance(0.)
        self.instances.append(self)
    def advance(self,t):
        if t>self.time:
            for s,a in self.pending.items(): self.actual[self.sta_index[s]]=a
            self.pending.clear()
        self.time=t
        self.snapshot={'actual_ap_ids':self.actual.copy(),'time_ns':round(t*1e9),
            'links':[{'sinr_db':20.,'rx_dbm':-60.,'measured':True} for _ in range(len(self.ap_ids)*len(self.sta_ids))],
            'delivered_bytes':[round(t*1e6)]*len(self.sta_ids),'offered_bytes':[round(t*2e6)]*len(self.sta_ids),
            'device_interference_dbm':[-100.]*(len(self.sta_ids)+len(self.ap_ids))}
        return self.snapshot
    def associate(self,values): self.pending.update(values)
    def set_cca(self,values): self.cca_calls.append(dict(values))
    def __enter__(self): return self
    def __exit__(self,*args): pass


def small_fixture():
    params,_,_=load_parameters(ROOT/'Experiment 3/simulation_parameters.json')
    params['controller_capacity']=(3,2)
    stas=[Station(i) for i in range(5)]
    aps=[AP(i,[i*3.,0.],[[0.,np.inf]],freq,40,20,-174,0,40)
         for i,freq in enumerate(params['channel_freqs'].values())]
    for ap in aps: ap.cluster_membership_history={0:ap.ap_id//2}
    configure_python_radio(aps,params)
    clusters={(2,2):{'sta_ids':[0,1],'ap_ids':[0,1],'response_time':.011},
              (3,2):{'sta_ids':[2,3,4],'ap_ids':[2,3],'response_time':.013}}
    scenario=prepare_scenario({'simulation_params':params,'STAs':stas,'APs':aps,'clusters':clusters,
                              'generated_duration':.04,'experiment_seed':42},42)
    sr_scenario={**scenario,'sr_schedule_version':SR_SCHEDULE_VERSION,
        'sr_agents':{a.ap_id:{'mdp_class':ch} for a,ch in zip(aps,params['channel_freqs'])},
        'sr_decision_times_dict':{0.:tuple(range(4))},'decision_times_dict':{0.:[],.04:[]}}
    sr=MultiClassSRController(sr_scenario,dict.fromkeys(params['channel_freqs'],0.),seed=42,
        options={'history_length':3,'episode_length':1,'agent_config':{'architecture':'DQA','hidden_sizes':(4,)}})
    qdb=QDBMS(3,2,architecture='RAPSOVA',zeta_small=27,zeta_high=243)
    qdb.approximate_rewards=False
    result={'qdb':qdb,'sr_global_models':sr.snapshot(),'sr_agent_config':sr.config,'sr_cca_values':tuple(sr.actions.values)}
    return params,scenario,sr,result


class MultiClassTests(unittest.TestCase):
    def test_design_has_five_unique_runs_and_four_correct_radars(self):
        params,_,controls=load_parameters(ROOT/'Experiment 3/simulation_parameters.json')
        configurations,radars=threshold_design(params,controls)
        self.assertEqual(len(configurations),5)
        self.assertEqual([r['target'] for r in radars],[(4,2),(5,3),(8,3),38])
        baseline=configurations['config_01']
        self.assertEqual(set(baseline['rapsova'].values()),{0.})
        self.assertEqual(set(baseline['sr'].values()),{0.})
        for radar in radars:
            self.assertEqual(len(radar['curves']),2)
            self.assertEqual(radar['curves'][0]['config'],'config_01')
            config=configurations[radar['curves'][1]['config']]
            changed=[(framework,key,value) for framework,mapping in config.items()
                     for key,value in mapping.items() if value != baseline[framework][key]]
            target=radar['target']
            expected=15*target[0]*target[1] if radar['framework']=='RAPSOVA' else 10.
            self.assertEqual(changed,[(radar['framework'].lower(),target,expected)])
            self.assertEqual(len(config['rapsova']),14)
            self.assertEqual(len(config['sr']),4)
        self.assertEqual(params['sr_ap_prop'],.5)
        self.assertEqual(params['sr_upload_frequency'],10000)
        self.assertEqual(params['zeta_small'],32)
        self.assertEqual(params['beta'],10)
        self.assertEqual(params['simulation_time_horizon'],2000.)

    def test_sr_channel_gates_and_paper_metrics_are_independent(self):
        params,scenario,sr,result=small_fixture()
        from spatial_reuse_dqn.scheduling import SRThresholdSchedule
        levels={38:0.,46:10.,151:10.,159:10.}
        sr.schedule=SRThresholdSchedule(params,{ch:[v] for ch,v in levels.items()},levels)
        for agent in sr.agents.values(): agent.update_count=1
        sr.previous_active=set(range(4));sr.reward_counts=dict.fromkeys(range(4),1)
        sr.reward_sums=dict.fromkeys(range(4),5.)
        for i in range(4): sr.round_rewards[i]=[5.]
        sr._federate(1000,set(range(4)))
        by_channel={e['channel']:e for e in sr.federation_events}
        self.assertEqual(by_channel[38]['accepted'],(0,))
        self.assertTrue(all(by_channel[ch]['accepted']==() for ch in (46,151,159)))
        metrics=sr.metrics_by_class(10.)
        self.assertEqual(sum(m['uploaded_updates'] for m in metrics.values()),1)
        self.assertEqual(metrics[46]['events'][0]['completed_episodes'],1)

    def test_frozen_evaluation_uses_one_network_all_clocks_and_same_metrics(self):
        params,scenario,sr,result=small_fixture()
        # Frozen agent stub yields balanced associations without any learning.
        created=[]
        def frozen(env,pair,qdb):
            agent=SimpleNamespace(architecture='DQN',select_action=Mock(return_value=2 if pair==(2,2) else 6))
            created.append(agent);return agent
        original=[s.connected_ap for s in scenario['STAs']]
        with patch('experiment_analysis.multiclass_evaluation._frozen_agent',side_effect=frozen):
            py=evaluate_network(result,scenario,params,progress=False)
        self.assertEqual(py['evaluation_sta_throughputs_mbps'].shape,(4,5))
        np.testing.assert_allclose(py['evaluation_jain_indices'],[.95]*4)
        self.assertEqual([h['time'] for h in py['inference_history']],[0.,.011,.013,.022,.026,.033,.039])
        self.assertEqual([s.connected_ap for s in scenario['STAs']],original)
        self.assertTrue(np.isfinite(py['window_mean_throughput_mbps']))
        native_params={**params,'radio_backend':'ns3'}
        with patch('experiment_analysis.multiclass_evaluation._frozen_agent',side_effect=frozen), \
             patch('experiment_analysis.multiclass_evaluation.Session',FakeSession), \
             patch('experiment_analysis.multiclass_evaluation.check_runtime'):
            native=evaluate_network(result,scenario,native_params,progress=False)
        np.testing.assert_array_equal(py['evaluation_required_rates_mbps'],native['evaluation_required_rates_mbps'])
        self.assertAlmostEqual(native['packet_delivery']['mean_delivered_throughput_per_sta_mbps'],8.)
        np.testing.assert_allclose(native['evaluation_jain_indices'],[1.,.95,.95,.95])
        self.assertEqual(len(FakeSession.instances[-1].cca_calls),4)
        self.assertEqual({ch for row in native['sr_inference_history'] for ch,_,_ in row['decisions']},set(params['channel_freqs']))

    def test_native_training_groups_uploads_by_mdp_class(self):
        params,scenario,sr,result=small_fixture()
        class Agent:
            def __init__(self,env,parameters,epsilon,**kwargs):
                self.epsilon=epsilon;self.step_count=0;self.replay_buffer=SimpleNamespace(push=Mock())
                self.parameters=parameters
            def select_action(self,state): return 0
            def train_step(self): self.step_count+=1
            def get_parameters(self): return self.parameters
        from DQN_architecture import DQN_Subcontroller
        controllers={}
        for i,(pair,c) in enumerate(scenario['clusters'].items()):
            controller=DQN_Subcontroller((i,0,0),0.,.02,c['sta_ids'],c['ap_ids'],3,episode_length=1)
            controller.agent_class=Agent
            controllers[i,0,0]=controller
        scenario.update(subcontrollers_agents=controllers,decision_times_dict={t:list(controllers) for t in (0.,.01,.02)})
        thresholds={(2,2):0.,(3,2):1e9}
        with patch('ns3_backend.experiment.Session',FakeSession),patch('ns3_backend.experiment.check_runtime'):
            trained=simulate_mdp_classes(scenario,thresholds,progress=False)
        rows={row['MDP_class']:row for row in trained['history']}
        self.assertTrue(rows[2,2]['upload_gate_passed']);self.assertFalse(rows[3,2]['upload_gate_passed'])
        self.assertGreater(trained['qdb'].request_value_strategy2((2,2)),0.)
        self.assertEqual(trained['qdb'].request_value_strategy2((3,2)),0.)
        self.assertEqual(set(trained['qdb_quality_history']),set(thresholds))

    def test_evaluation_factory_represents_all_classes_without_running_generator(self):
        params,_,_=load_parameters(ROOT/'Experiment 3/simulation_parameters.json')
        def factory(params,interactions,n,m,**kwargs):
            return SimpleNamespace(stas=[Station(i) for i in range(n)],
                aps=[AP(i,[i,0],[[0,np.inf]],5.19,40,20,-174,0,40) for i in range(m)]),[]
        with patch('experiment_analysis.multiclass_evaluation.fixed_mobile_cluster',side_effect=factory):
            net=make_evaluation_network(params,duration=.02)
        self.assertEqual(len(net['STAs']),70);self.assertEqual(len(net['APs']),35)
        self.assertEqual(set(net['clusters']),set(class_architectures(params)))
        self.assertEqual(len(set(a.central_freq for a in net['APs'])),4)
        self.assertEqual(len(set(s.sta_id for s in net['STAs'])),70)

    def test_joint_training_sums_every_class_and_passes_all_thresholds(self):
        from experiment_analysis.multiclass import _train
        params,scenario,sr,base=small_fixture()
        scenario=sr.scenario
        scenario.update(subcontrollers_agents={},Free_STAs={},Clusters={})
        thresholds={'rapsova':{(2,2):60.,(3,2):90.},'sr':dict.fromkeys(params['channel_freqs'],10.)}
        history=[]
        for t,reward in [(.01,5.),(.02,6.)]:
            for pair in thresholds['rapsova']:
                history.append({'MDP_class':pair,'scheduled_upload_reached':True,
                    'scheduled_upload_time':t,'upload_gate_passed':True,'cumulative_rewards':[reward]})
            for ch in params['channel_freqs']:
                sr.paper_history.append({'MDP_class':(ch,),'scheduled_upload_reached':True,
                    'scheduled_upload_time':t,'upload_gate_passed':True,'cumulative_rewards':[reward]})
        qdb=base['qdb'];qdb.quality_history={pair:[] for pair in thresholds['rapsova']}
        values=(4,0.,{},scenario['STAs'],scenario['APs'],{}, {},{},qdb)
        with patch('experiment_analysis.multiclass.MultiClassSRController',return_value=sr), \
             patch('experiment_analysis.multiclass.simulate_collaboration',return_value=values) as simulate, \
             patch('experiment_analysis.multiclass.collect_rapsova_history',return_value=history):
            result=_train({'scenario':scenario,'times':[0.,.01,.02],'seed':42},thresholds,{},False)
        self.assertEqual(simulate.call_args.kwargs['max_thresholds'],thresholds['rapsova'])
        components=[*result['rapsova_class_metrics'].values(),*result['sr_class_metrics'].values()]
        self.assertEqual(len(components),6)
        self.assertEqual(result['total_overhead_bytes'],sum(m['total_overhead_bytes'] for m in components))
        self.assertAlmostEqual(result['learning_performance'],6.)

    def test_notebook_compiles_and_four_radars_have_two_curves(self):
        from test_multiclass_paper import figure_fixture
        nb=json.loads((ROOT/'Experiment 3/Experiment_3.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),cell['id'],'exec')
        scope={'PROJECT_ROOT':ROOT, **figure_fixture()}
        with patch.object(plt,'show'), patch('matplotlib.figure.Figure.savefig') as save:
            for i in range(1,5):
                source=next(''.join(c['source']) for c in nb['cells'] if c['id']==f'exp3-figure-{i}-plot')
                exec(compile(source,'radar','exec'),scope)
                fig=scope['radar_figure']
                self.addCleanup(plt.close,fig)
                self.assertEqual(len(fig.axes[0].lines),2)
                self.assertEqual(len(fig.legends[0].get_texts()),2)
                self.assertEqual(sum('Overhead' in t.get_text() for t in fig.axes[0].texts),1)
                self.assertEqual(len(scope['STYLE']['axis_labels']),5)
                self.assertEqual(tuple(fig.get_size_inches()),(5.2,5.2))
                self.assertEqual(save.call_args.kwargs['bbox_inches'],'tight')
                self.assertEqual(save.call_args.kwargs['pad_inches'],0)
        self.assertEqual(len(scope['radar_figures']),4)


if __name__=='__main__': unittest.main()

"""Experiment 2 wiring and metrics with stubs; no experiment or RL training."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiment_analysis.coexistence import load_parameters, arm_key, run_arm, evaluate_arm, metric_row
from experiment_analysis.coexistence_sr import CoexistenceSRController, PacketRadioHistory, FrozenPacketSR
from experiment_analysis.delivered_throughput import normalize_radar_metrics
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from spatial_reuse_dqn.config import DQNConfig
from spatial_reuse_dqn.network_environment import NetworkSREnvironment
from cluster_environment import Cluster_Environment
from python_radio import configure_python_radio
from nodes import AP

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    params,seed,target,controls = load_parameters(ROOT/'Experiment 2/simulation_parameters.json')
    params['training_device'] = 'cpu'  # General wiring tests stay hardware-independent.
    params['sr_upload_frequency'] = 1
    scenario = {'simulation_params':params,'sr_schedule_version':SR_SCHEDULE_VERSION,
        'sr_agents':{i:{'mdp_class':38} for i in (0,1)},
        'sr_decision_times_dict':{0.:(0,1),.01:(0,1)},
        'decision_times_dict':{0.:[],.01:[],.02:[]}}
    return scenario


class CoexistenceTests(unittest.TestCase):
    def controller(self, threshold=0., enabled=True):
        return CoexistenceSRController(fixture(),threshold,enabled=enabled,
            options={'history_length':3,'episode_length':1,'agent_config':{
                'architecture':'DQA','hidden_sizes':(4,), 'batch_size':2,'replay_capacity':4}})

    def test_json_and_notebook_structure(self):
        params,seed,target,controls = load_parameters(ROOT/'Experiment 2/simulation_parameters.json')
        saved=json.loads((ROOT/'Experiment 2/simulation_parameters.json').read_text(encoding='utf-8'))
        self.assertEqual(target,tuple(saved['target_mdp_class']))
        self.assertEqual(params['channel_freqs'],{38:5.19})
        self.assertEqual(controls['rapsova_thresholds'],[0.,200.])
        self.assertEqual(controls['sr_thresholds'],[0.,10.])
        self.assertEqual(params['reward_mode'],'shannon_demand_load_v1')
        self.assertEqual(params['training_device'],'cpu')
        self.assertEqual(controls['sr_options']['device'],'cpu')
        nb=json.loads((ROOT/'Experiment 2/Experiment_2.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),cell['id'],'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'],[])

    def test_threshold_gates_and_sr_paper_totals_include_rejected_rewards(self):
        controller=self.controller(10.)
        controller.previous_active={0,1}
        for agent in controller.agents.values(): agent.update_count=1
        controller.reward_counts={0:1,1:1};controller.reward_sums={0:11.,1:10.}
        controller.round_rewards[0]=[11.];controller.round_rewards[1]=[10.]
        controller._federate(1,{0,1})
        self.assertEqual(controller.federation_events[-1]['accepted'],(0,))
        for agent in controller.agents.values(): agent.update_count+=1
        controller.reward_counts={0:1,1:1};controller.reward_sums={0:12.,1:11.}
        controller.round_rewards[0]=[12.];controller.round_rewards[1]=[11.]
        controller._federate(2,{0,1})
        metrics=controller.paper_metrics(.02)
        self.assertEqual(metrics['uploaded_updates'],1)
        self.assertAlmostEqual(metrics['learning_performance'],1+np.exp(-.5))
        self.assertEqual(metrics['total_overhead_bytes'],metrics['local_update_bytes'])
        zero=self.controller(0.)
        zero.previous_active={0,1}
        for agent in zero.agents.values(): agent.update_count=1
        zero.reward_counts={0:1,1:1};zero.reward_sums={0:0.,1:0.}
        zero._federate(1,{0,1})
        self.assertEqual(zero.federation_events[-1]['accepted'],(0,1))

    def test_packet_history_uses_completed_transmitter_counters(self):
        radio=PacketRadioHistory(3,.01)
        radio.session=SimpleNamespace(ap_ids=[0],sta_ids=[1],set_cca=Mock(),snapshot={
            'tx_delivered_bytes':[100,200],'device_interference_dbm':[-110.,-60.]})
        row=radio.step(0.,[],[],{('ap',0):-72.})
        self.assertEqual(row['device_rates_mbps'][('ap',0)],0.)
        radio.session.snapshot['tx_delivered_bytes']=[1100,2200]
        radio.complete_slot()
        self.assertAlmostEqual(row['device_rates_mbps'][('ap',0)],.8)
        self.assertAlmostEqual(row['device_rates_mbps'][('sta',1)],1.6)
        np.testing.assert_allclose(radio.observation(('sta',1)),[0.,0.,.5])

    def test_interference_is_published_only_after_slot_completion(self):
        controller=self.controller(enabled=False)
        controller.end_time=.02
        row={'time':0.,'device_rates_mbps':{},'link_interference_mw':{2:{0:1e-7}}}
        controller.history=[row];controller.fixed_pending=row
        sta=SimpleNamespace(sta_id=2)
        controller.before_event(.005,[sta],[])
        self.assertFalse(hasattr(sta,'python_interference_mw'))
        controller.before_event(.01,[sta],[])
        self.assertEqual(sta.python_interference_mw,{0:1e-7})
        self.assertEqual(controller.paper_metrics(.01)['learning_performance'],0.)

    def test_shannon_training_reward_is_finite_with_negative_sinr(self):
        ap=AP(0,[0.,0.],[[0.,1.]],5.19,40,20,-174,0,40)
        sta=SimpleNamespace(get_position=lambda t:np.array([50.,0.]),get_data_rate=lambda t:10.,
                            python_interference_mw={0:1e-3})
        params=fixture()['simulation_params']
        configure_python_radio([ap],params)
        env=Cluster_Environment([sta],[ap]);env.reward_mode='shannon_demand_load_v1'
        env.connection_matrix=np.ones((1,1),int);ap.load=1
        self.assertLess(env._get_link_sinrs_db(0.)[0,0],0.)
        expected=env.get_theoretical_link_capacities(0.)[0]/(10*np.log(2))
        self.assertGreater(env._get_reward(0.),0.)
        self.assertAlmostEqual(env._get_reward(0.),expected)

    def test_slotted_radio_interference_reaches_rapsova_state(self):
        params=fixture()['simulation_params']
        aps=[AP(i,[i*10.,0.],[[0.,1.]],5.19,40,20,-174,0,40) for i in range(2)]
        stas=[SimpleNamespace(sta_id=i, connected_ap=aps[i], data_rates=[10.],
                max_tx_power=20., is_active=lambda t:True,
                get_position=lambda t,i=i:np.array([i*10.+1.,0.]),
                get_data_rate=lambda t:10.) for i in range(2)]
        configure_python_radio(aps,params)
        env=Cluster_Environment(stas,aps)
        clean=env._get_link_sinrs_db(0.)
        radio=NetworkSREnvironment(params,seed=42)
        row=radio.step(0.,stas,aps,{('ap',i):-10. for i in range(2)})
        self.assertTrue(np.isfinite(list(row['sta_rates_mbps'].values())).all())
        self.assertEqual(set(row['link_interference_mw']),{0,1})
        for sta in stas:
            sta.python_interference_mw=row['link_interference_mw'][sta.sta_id]
        coupled=env._get_link_sinrs_db(0.)
        self.assertTrue(np.all(coupled <= clean))
        self.assertTrue(np.any(coupled < clean-1.))

    def test_invalid_evaluation_options_do_not_start_radio(self):
        params=fixture()['simulation_params']
        for backend,duration in [('typo',10.),('python',0.),('python',.015)]:
            params['radio_backend']=backend
            with self.subTest(backend=backend,duration=duration), \
                 patch('experiment_analysis.coexistence.evaluate_python_arm') as evaluate:
                with self.assertRaises(ValueError):
                    evaluate_arm({},None,params,duration=duration)
                evaluate.assert_not_called()

    def test_python_runner_consumes_configuration_progress_iterator(self):
        from simulation import simulate_collaboration
        times=[0.,.01,.02]
        scenario={'simulation_params':{'controller_capacity':(2,2)},
                  'STAs':[], 'APs':[], 'subcontrollers_agents':{}, 'Clusters':{},
                  'decision_times_dict':{t:[] for t in times}, 'Free_STAs':{}}
        progress=Mock(side_effect=iter)
        completed=Mock()
        simulate_collaboration(scenario,raw=True,progress=progress,event_callback=completed)
        progress.assert_called_once_with(times)
        self.assertEqual([c.args[0] for c in completed.call_args_list],times)

    def test_native_dispatch_uses_committed_models_and_no_local_agents(self):
        sr=self.controller()
        params=fixture()['simulation_params'];params['radio_backend']='ns3'
        result={'sr_global_models':sr.snapshot(),'sr_agent_config':sr.config,
            'sr_cca_values':tuple(sr.actions.values),'qdb':object(),
            'rapsova_enabled':True,'sr_enabled':True,'thresholds':(0.,10.)}
        with patch('experiment_analysis.coexistence.evaluate_policy',return_value={'ok':True}) as run:
            actual=evaluate_arm(result,object(),params,progress=False)
        self.assertEqual(actual,{'ok':True})
        kwargs=run.call_args.kwargs
        self.assertIs(kwargs['qdb'],result['qdb'])
        frozen=kwargs['sr_policy']
        self.assertEqual(frozen.agent.update_count,0)
        self.assertTrue(all(not p.requires_grad for p in frozen.agent.online_network.parameters()))
        for key,value in frozen.agent.online_network.state_dict().items():
            self.assertNotEqual(value.data_ptr(),result['sr_global_models'][38][key].data_ptr())
            self.assertTrue(torch.equal(value,result['sr_global_models'][38][key]))

    def test_standalone_cache_identity_does_not_use_inactive_threshold(self):
        self.assertEqual(arm_key(200.,None),(200.,None))
        scenario=fixture();scenario['experiment_seed']=42
        with patch('experiment_analysis.coexistence.training_signature',return_value={}), \
             patch('experiment_analysis.coexistence.load_or_train',return_value={'cached':True}) as cache, \
             patch('experiment_analysis.coexistence._train_arm') as train:
            run_arm(scenario,(5,3),200.,None,folder='not-written',progress=False)
        self.assertEqual(cache.call_args.args[0]['arm'],(200.,None))
        train.assert_not_called()

    def test_training_device_does_not_invalidate_physical_scenario(self):
        from experiment_analysis.coexistence_scenario import generation_signature
        params=fixture()['simulation_params']
        cpu=generation_signature(params,42)
        params['training_device']='cuda'
        self.assertEqual(generation_signature(params,42),cpu)

    def test_unavailable_cuda_fails_before_cache_fingerprinting(self):
        scenario=fixture()
        scenario['simulation_params']['training_device']='cuda'
        with patch('rl_common.torch.cuda.is_available',return_value=False), \
             patch('experiment_analysis.coexistence.training_signature') as signature:
            with self.assertRaisesRegex(RuntimeError,'CUDA'):
                run_arm(scenario,(5,3),0.,None,folder='not-written',progress=False)
        signature.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA is not available')
    def test_cuda_optimizers_and_portable_qdb_sr_snapshots(self):
        from DQA_architecture import DQA, DQA_Subcontroller
        from spatial_reuse_dqn.experience import Transition
        controller=DQA_Subcontroller((0,0,0),0.,1.,list(range(5)),list(range(3)),2)
        initial=[(DQA(23,15).get_parameters(),1.),0,0.,[0.,0.,0.,0.]]
        controller.initialize(initial,dict.fromkeys(range(5),object()),
                              dict.fromkeys(range(3),object()),device='cuda')
        agent=controller.agent
        state=np.zeros(23,dtype=np.float32)
        for _ in range(agent.batch_size):
            agent.replay_buffer.push(state,0,1.,state,False)
        agent.train_step()
        self.assertEqual(agent.step_count,1)
        self.assertEqual(agent.device.type,'cuda')
        self.assertTrue(all(p.device.type=='cuda' for p in agent.policy_net.parameters()))
        self.assertTrue(all(s['exp_avg'].device.type=='cuda' for s in agent.optimizer.state.values()))
        self.assertTrue(all(p.device.type=='cpu' for p in agent.get_parameters().values()))
        sr=CoexistenceSRController(fixture(),0.,options={'device':'cuda','history_length':3,
            'agent_config':{'architecture':'DQA','hidden_sizes':(4,), 'batch_size':2,'replay_capacity':4}})
        for local in sr.agents.values():
            for _ in range(2):
                local.observe(Transition(np.zeros(3,np.float32),0,1.,np.zeros(3,np.float32),False))
            self.assertEqual(local.update_count,1)
            self.assertTrue(all(s['exp_avg'].device.type=='cuda' for s in local.optimizer.state.values()))
        sr.previous_active={0,1}; sr.reward_counts={0:1,1:1}; sr.reward_sums={0:1.,1:1.}
        sr._federate(1,{0,1})
        snapshot=sr.snapshot()
        self.assertTrue(all(t.device.type=='cpu' for t in snapshot[38].values()))
        frozen=FrozenPacketSR(snapshot[38],sr.config,sr.actions.values)
        self.assertEqual(frozen.agent.device.type,'cpu')

    def test_four_radars_have_three_comparisons_with_shared_normalization(self):
        nb=json.loads((ROOT/'Experiment 2/Experiment_2.ipynb').read_text(encoding='utf-8'))
        source=next(''.join(c['source']) for c in nb['cells'] if c['id']=='exp2-radars')
        pairs=[(0.,0.),(0.,10.),(200.,0.),(200.,10.)]
        keys=pairs+[(0.,None),(200.,None),(None,0.),(None,10.)]
        raw=pd.DataFrame([[i+1,8-i,10+i,.7,4+i] for i in range(8)])
        scope=dict(np=np,pd=pd,plt=plt,raw_metrics=raw,arm_keys=keys,threshold_pairs=pairs,
                   EVALUATION_BACKEND='ns3',normalize_radar_metrics=normalize_radar_metrics)
        with patch.object(plt,'show'):
            exec(compile(source,'radars','exec'),scope)
        self.assertEqual(len(scope['radar_figures']),4)
        for fig in scope['radar_figures'].values():
            self.assertEqual(len(fig.axes[0].lines),3)
            plt.close(fig)
        np.testing.assert_array_equal(scope['scores'][(200.,None)],scope['normalized'][5])


if __name__=='__main__': unittest.main()

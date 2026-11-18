"""Physical-time cutoffs across the shared stages; only small deterministic runs."""
from copy import deepcopy
from importlib import import_module
import inspect
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiment_pipeline import Simulate, Evaluate
from experiment_pipeline.simulate import _PROTOCOLS
from experiment_analysis import multiclass, sequence_experiment
from experiment_analysis.coexistence_evaluation import scenario_tail
from scenario_duration import simulation_prefix, resolve_simulation_duration
from simulation import decision_times
from test_objective_spaces_notebook import tiny_scenario
from test_coexistence_tail import small_scenario, FakeSession
from test_multiclass import FakeSession as TrainingSession
from test_sr_calibration_diagnostic import fixture as sr_fixture
from test_sr_model_calibration import tiny_params, fixed_pairs
from model_calibration import sr

ROOT=Path(__file__).resolve().parents[1]
SR_OPTIONS={'history_length':3, 'episode_length':1, 'record_reward_history':False,
            'agent_config':{'architecture':'DQA','hidden_sizes':(4,), 'batch_size':2,'replay_capacity':4}}


class DurationTests(unittest.TestCase):
    def test_prefix_validation_and_default_preserve_source_and_absolute_indices(self):
        scenario=tiny_scenario()
        original=pickle.dumps(scenario)
        self.assertIs(simulation_prefix(scenario), scenario)
        self.assertIs(simulation_prefix(scenario,.06), scenario)
        self.assertIs(simulation_prefix(scenario,500.), scenario)
        limited=simulation_prefix(scenario,.035)
        self.assertEqual(decision_times(limited), [0.,.01,.02,.03])
        self.assertEqual(limited['generated_duration'],.06)
        self.assertEqual(limited['simulation_params'],scenario['simulation_params'])
        self.assertIs(limited['APs'],scenario['APs'])
        self.assertEqual(limited['sr_aggregation_round_times'],[.02])
        self.assertEqual(pickle.dumps(scenario),original)
        for value in (0.,-1.,True,np.nan,np.inf,'500'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,'simulation_duration'):
                Simulate(scenario, simulation_duration=value)
        self.assertEqual(resolve_simulation_duration(None,2000.),2000.)

    def test_every_simulate_protocol_accepts_the_common_duration_control(self):
        for name,(module,function) in _PROTOCOLS.items():
            parameters=inspect.signature(getattr(import_module(module),function)).parameters
            with self.subTest(protocol=name):
                self.assertTrue('simulation_duration' in parameters or any(
                    p.kind==inspect.Parameter.VAR_KEYWORD for p in parameters.values()))

    def test_multiclass_stops_mid_visit_and_separates_cache_from_full_run(self):
        scenario=tiny_scenario()
        original=pickle.dumps(scenario)
        batch=multiclass.prepare_training(scenario,scenario['simulation_params'],42)
        thresholds={'rapsova':{(2,2):0.},'sr':dict.fromkeys(scenario['simulation_params']['channel_freqs'],0.)}
        with TemporaryDirectory() as folder:
            limited=Simulate(batch,thresholds,folder=folder,sr_options=SR_OPTIONS,progress=False,
                             simulation_duration=.04,protocol='multiclass')
            self.assertEqual(limited['training_end_time'],.04)
            self.assertEqual(limited['training_steps'],5)
            self.assertEqual(limited['simulation_duration'],.04)
            self.assertEqual(limited['rapsova_class_metrics'][2,2]['triggering_events'],1)
            self.assertEqual(limited['rapsova_class_metrics'][2,2]['truncated_visits_excluded'],1)
            self.assertEqual({e['time'] for e in limited['sr_federation_events']},{.02,.04})
            self.assertTrue(all(t <= .04 for row in limited['history'] for t in row['decision_times']))
            with patch.object(multiclass,'_train',side_effect=AssertionError('Should use the prefix cache')):
                again=Simulate(batch,thresholds,folder=folder,sr_options=SR_OPTIONS,progress=False,
                               simulation_duration=.04,protocol='multiclass')
            self.assertTrue(again['training_cache_hit'])
            full=Simulate(batch,thresholds,folder=folder,sr_options=SR_OPTIONS,progress=False,protocol='multiclass')
            self.assertEqual(full['training_end_time'],.06)
            self.assertNotEqual(full['training_cache_path'],limited['training_cache_path'])
            same=Simulate(batch,thresholds,folder=folder,sr_options=SR_OPTIONS,progress=False,
                          simulation_duration=.06,protocol='multiclass')
            self.assertTrue(same['training_cache_hit'])
        self.assertEqual(pickle.dumps(scenario),original)

    def test_prepared_batch_progress_and_explicit_duration_have_identical_cache_identity(self):
        scenario=tiny_scenario()
        batch=multiclass.prepare_training(scenario,scenario['simulation_params'],42,simulation_duration=.04)
        again=multiclass.limit_training_batch(batch,.04)
        self.assertEqual(batch['times'],again['times'])
        self.assertEqual(batch['signature'],again['signature'])

    def test_sequence_training_uses_only_the_prefix_of_each_threshold_sequence(self):
        scenario=tiny_scenario()
        design=sequence_experiment.build_sequence_design(scenario,n_points=2)
        batch=sequence_experiment.prepare_sequence_training(scenario,scenario['simulation_params'],42,design)
        sequence=sequence_experiment.decode_sequence(design,0)
        with TemporaryDirectory() as folder:
            result=Simulate(batch,sequence,folder=folder,sr_options=SR_OPTIONS,progress=False,
                            simulation_duration=.035,protocol='multiclass_sequences')
        self.assertEqual(result['training_end_time'],.03)
        self.assertEqual(result['threshold_sequences'],sequence)
        self.assertEqual(len(result['applied_thresholds'][2,2]),1)
        self.assertEqual(len(result['applied_thresholds'][38]),1)
        self.assertEqual(result['simulation_duration'],.035)

    def test_experiment2_coexistence_and_native_single_class_obey_duration(self):
        # Use real test nodes from the joint fixture; keep Experiment 2 sampling metadata.
        joint=tiny_scenario()
        joint['simulation_params'].update(sr_selected_channel=38)
        joint['sr_participation']={'channel':38,'ap_prop':.5,'background_cca_dbm':-81.,
                                  'eligible_ap_ids':(0,1),'selected_ap_ids':(1,)}
        joint['sr_agents']={1:{'mdp_class':38}}
        joint['sr_decision_times_dict']={t:(1,) for t in joint['sr_decision_times_dict']}
        with TemporaryDirectory() as folder:
            limited=Simulate(joint,(2,2),0.,0.,folder=folder,seed=42,sr_options=SR_OPTIONS,
                             simulation_duration=.04,progress=False,protocol='coexistence')
        self.assertEqual(limited['training_end_time'],.04)
        self.assertEqual({e['time'] for e in limited['sr_federation_events']},{.02,.04})
        native=tiny_scenario()
        native['simulation_params']['radio_backend']='ns3'
        with patch('ns3_backend.experiment.Session',TrainingSession), patch('ns3_backend.experiment.check_runtime'):
            result=Simulate(native,(2,2),simulation_duration=.04,progress=False)
        self.assertEqual(result['training_end_time'],.04)
        self.assertTrue(all(not r['upload_gate_passed'] for r in result['history'] if r['scheduled_upload_time']==.05))

    def test_fixed_policy_keeps_only_complete_transitions_and_episode_totals(self):
        from DQA_architecture import DQA, DQA_Agent
        from fixed_cluster import fixed_mobile_cluster
        from wlan_parameters import default_simulation_params
        params=default_simulation_params()
        env,times=fixed_mobile_cluster(params,4)
        weights=DQA(env.state_dim,env.num_stas*env.num_aps).get_parameters()
        agents=[]
        def make_agent(**kwargs):
            agent=DQA_Agent(**kwargs)
            agents.append(agent)
            return agent
        result=Simulate(env,params,make_agent,weights,1.,2,2,times,seed=42,
                        options={'batch_size':2,'device':'cpu'},progress=False,
                        simulation_duration=(times[3]+times[4])/2,protocol='fixed_policy')
        self.assertEqual(result['training_end_time'],times[3])
        self.assertEqual(len(result['episode_rewards']),1)
        self.assertEqual(len(agents[0].replay_buffer),3)
        self.assertEqual(agents[0].step_count,2)
        self.assertEqual(result['partial_episode_reward'],agents[0].replay_buffer.buffer[-1][2])
        np.testing.assert_array_equal(agents[0].training_times,times[:4])

    def test_native_fixed_policy_ends_before_an_incomplete_transition(self):
        from test_ns3_backend import fixture, StubAgent, FakeSession as FixedSession
        scenario=fixture()
        layout=SimpleNamespace(stas=scenario['STAs'],aps=scenario['APs'],scenario_duration=.1)
        with patch('ns3_backend.environment.Session',FixedSession):
            result=Simulate(layout,scenario['simulation_params'],StubAgent,{'w':torch.tensor([4.])},
                            .2,1,2,[0.,.011,.022],seed=42,progress=False,
                            simulation_duration=.015,protocol='fixed_policy')
        self.assertEqual(result['training_end_time'],.011)
        self.assertEqual(len(result['episode_rewards']),0)
        self.assertGreater(result['partial_episode_reward'],0)

    def test_rapsova_diagnostic_consumes_only_thresholds_for_completed_visits(self):
        from test_calibration_diagnostics_functions import scripted_fixture
        from experiment_analysis import single_class
        calibration,scenario=scripted_fixture()
        original=pickle.dumps(scenario)
        with patch.object(single_class,'NetworkSREnvironment') as radio:
            radio.return_value.dt=.01
            result=Simulate(scenario,calibration,threshold_sequence=[20.,0.,100.,0.,0.],
                            simulation_duration=3.5,progress=False,return_details=True,
                            protocol='rapsova_diagnostic')
        self.assertEqual(result['training_end_time'],3.5)
        self.assertEqual(result['threshold_sequence'],(20.,0.))
        self.assertEqual(result['uploads'],1)
        self.assertEqual(result['paper_metrics']['truncated_visits_excluded'],2)
        self.assertEqual(pickle.dumps(scenario),original)

    def test_frozen_evaluation_ends_at_training_cutoff_with_original_demands(self):
        scenario=small_scenario()
        original=pickle.dumps(scenario)
        params=deepcopy(scenario['simulation_params'])
        window=scenario_tail(scenario,params,duration=.02,end_time=.04)
        self.assertEqual((window['source_start_time'],window['source_end_time']),(.02,.04))
        result={'training_end_time':.04,'qdb':SimpleNamespace(approximate_rewards=False),
                'simulation_parameters':params,'target_class':(2,2),'thresholds':(0.,None),
                'rapsova_enabled':True,'sr_enabled':False,'initial_cca_dbm':-62.}
        agent=SimpleNamespace(architecture='DQA',select_action=Mock(return_value=0))
        with patch('experiment_analysis.coexistence_evaluation.Session',FakeSession), \
             patch('experiment_analysis.coexistence_evaluation._frozen_agent',return_value=agent):
            measured=Evaluate(result,scenario,params,duration=.02,progress=False,protocol='coexistence_tail')
        self.assertEqual((measured['evaluation_start_time'],measured['evaluation_end_time']),(.02,.04))
        self.assertEqual(measured['evaluation_scope'],'final window of simulated prefix')
        self.assertEqual(measured['source_scenario_duration'],.06)
        self.assertEqual(pickle.dumps(scenario),original)
        with self.assertRaises(ValueError):
            scenario_tail(scenario,params,duration=.05,end_time=.04)

    def test_sr_diagnostic_and_round_do_not_force_federation_at_partial_cutoff(self):
        scenario=sr_fixture()
        original=pickle.dumps(scenario)
        result=Simulate(scenario,[0.,0.,0.],simulation_duration=.11,return_details=True,
                        progress=False,protocol='sr_diagnostic')
        self.assertEqual(result['training_end_time'],.11)
        self.assertEqual(len(result['sr_federation_events']),1)
        self.assertEqual(pickle.dumps(scenario),original)
        with patch.object(sr,'generate_cluster_pairs',side_effect=fixed_pairs):
            branch=sr._make_branch(tiny_params(),'38',0)
        partial=Simulate(branch,0,simulation_duration=.03,protocol='sr_round')
        self.assertIsNone(partial)
        self.assertEqual(branch['controller'].last_finished_slot,2)
        self.assertEqual(branch['controller'].round_records,[])
        complete=Simulate(branch,0,simulation_duration=.08,protocol='sr_round')
        self.assertEqual(complete['time_s'],.08)

    def test_notebooks_set_500_and_pass_it_to_training_and_progress(self):
        for number in (2,3):
            notebook=json.loads((ROOT/f'Experiment {number}'/f'Experiment_{number}.ipynb').read_text(encoding='utf-8'))
            codes={c['id']:''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code'}
            self.assertTrue(next(iter(codes.values())).startswith('SIMULATION_DURATION = 500.0'))
            self.assertGreaterEqual(codes[f'exp{number}-training'].count('simulation_duration=SIMULATION_DURATION'),2)
            self.assertIn('SIMULATION_DURATION changed',codes[f'exp{number}-evaluation'])

    def test_multiclass_figures_accept_500_second_runs_and_their_final_window(self):
        from test_multiclass_paper import figure_fixture
        figures=figure_fixture(training_duration=500.)
        self.assertEqual(len(figures),4)
        for data in figures.values():
            self.assertEqual(data['training_end_time'],500.)
            self.assertEqual(data['simulation_duration'],500.)
            self.assertEqual(data['evaluation']['start_time_s'],490.)
            self.assertEqual(data['evaluation']['end_time_s'],500.)
            self.assertEqual(data['raw_values'][0,1],140.+20./.5)


if __name__=='__main__':
    unittest.main()

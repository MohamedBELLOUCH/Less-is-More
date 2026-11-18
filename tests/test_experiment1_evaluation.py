"""Notebook evaluation wiring, using stubs only (no generation or training)."""

import ast
import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from network_evaluation import network_evaluation_window
from experiment_pipeline import Generate, Evaluate


class ExperimentEvaluationTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'Experiment 1/Experiment_1.ipynb'
        self.cells = {c['id']: ''.join(c['source']) for c in json.loads(path.read_text(encoding='utf-8'))['cells']}
        self.scope = dict(copy=copy, np=np, random=random, torch=torch, json=json,
                          evaluate_threshold_experiment=Evaluate,
                          make_target_evaluation_network=lambda *a, **k: Generate(
                              *a, protocol='evaluation_cluster', **k))
        for name in ('exp1-scenario-cache', 'exp1-training-implementation',
                     'exp1-run-training', 'exp1-frozen-evaluation'):
            tree = ast.parse(self.cells[name])
            nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
            exec(compile(ast.Module(body=nodes, type_ignores=[]), name, 'exec'), self.scope)

    def test_evaluation_backend_is_independent_and_retains_training_provenance(self):
        saved_params = {'radio_backend': 'python', 'beta': .07, 'alpha_6': .05,
                        'ns3': {'command': [], 'mcs': 4}}
        first = {'simulation_parameters': copy.deepcopy(saved_params)}
        second = copy.deepcopy(first)
        live_ns3 = {'command': ['new-worker'], 'mcs': 4}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'parameters.json'
            path.write_text(json.dumps({'beta': .9, 'ns3': live_ns3}), encoding='utf-8')
            self.scope['PARAMETERS_PATH'] = path
            prepare = self.scope['make_evaluation_parameters']
            packet = prepare(first, second, {}, 'ns3')
            analytical = prepare(first, second, {}, 'python')
        self.assertEqual(packet['radio_backend'], 'ns3')
        self.assertEqual(packet['ns3'], live_ns3)
        self.assertEqual(packet['beta'], .07)
        self.assertEqual(packet['alpha_6'], .05)
        self.assertEqual(analytical, saved_params)
        self.assertEqual(first['simulation_parameters'], saved_params)
        self.assertEqual(second['simulation_parameters'], saved_params)
        second['simulation_parameters']['beta'] = .08
        with self.assertRaisesRegex(ValueError, 'same simulation parameters'):
            prepare(first, second, {}, 'python')
        with self.assertRaisesRegex(ValueError, 'EVALUATION_BACKEND'):
            prepare(first, first, {}, 'invalid')

    def test_python_trained_result_dispatches_to_packet_evaluation(self):
        params = {'radio_backend': 'ns3'}
        environment = SimpleNamespace(num_stas=5, num_aps=3, experiment_params=params)
        qdb = SimpleNamespace(approximate_rewards=False)
        result = {'target_class': (5, 3), 'qdb': qdb,
                  'simulation_parameters': {'radio_backend': 'python'}}
        with patch('ns3_backend.experiment.evaluate_policy', return_value={'radio_backend': 'ns3'}) as evaluate:
            measured = self.scope['evaluate_threshold_experiment'](result, environment, progress=False)
        self.assertEqual(measured['radio_backend'], 'ns3')
        evaluate.assert_called_once_with(environment, params, qdb=qdb, duration=10.,
                                         seed=1042, progress=False, name='RAPSOVA')
        self.assertEqual(result['simulation_parameters']['radio_backend'], 'python')

    def test_training_uses_full_scenario_without_evaluation_tail(self):
        params = {'simulation_time_horizon': 100., 'beta': .1}
        scenario = {'simulation_params': params, 'experiment_seed': 42,
                    'experiment_target_class': (5, 3), 'stopping_time': 100.,
                    'decision_times_dict': {0.: [], 99.: [], 100.: []}}
        trainer = Mock(return_value={'training_end_time': 100., 'threshold': 0.,
                                     'history': [], 'uploads': 0})
        self.scope.update(load_experiment_parameters=lambda: (params, 42, (5, 3)),
                          scenario=scenario, MAX_STEPS=None,
                          TRAINING_SEED=None, OMEGA=0., FIXED_CCA_DBM=-82.,
                          simulate_single_mdp_class=trainer, PROJECT_ROOT=Path('.'),
                          training_signature=Mock(return_value={}),
                          load_or_train=lambda signature, folder, train: train())
        trainer_patch = patch('experiment_analysis.single_class.simulate_single_mdp_class', trainer)
        signature_patch = patch('experiment_cache.training_signature', return_value={})
        cache_patch = patch('experiment_cache.load_or_train',
                            side_effect=lambda signature, folder, train: train())
        for stub in (trainer_patch, signature_patch, cache_patch):
            stub.start()
            self.addCleanup(stub.stop)
        result = self.scope['run_threshold_experiment'](0.)
        self.assertIsNone(trainer.call_args.kwargs['horizon'])
        self.assertEqual(result['simulation_parameters'], params)
        self.assertNotIn('evaluation_start_time', result)
        self.scope['MAX_STEPS'] = 1
        self.scope['run_threshold_experiment'](0.)
        self.assertEqual(trainer.call_args.kwargs['horizon'], 1)

    def test_random_network_factory_uses_exact_class_shared_parameters_and_no_training(self):
        environment = SimpleNamespace(stas=[SimpleNamespace()], aps=[SimpleNamespace()])
        factory = Mock(return_value=(environment, np.array([0., 10.])))
        stub = patch('fixed_cluster.fixed_mobile_cluster', factory)
        stub.start()
        self.addCleanup(stub.stop)
        params = {'beta': .07, 'alpha_6': .05, 'sta_base_params': {'data_rates': [10, 30, 50]}}
        numpy_before, python_before = np.random.get_state(), random.getstate()
        result = self.scope['make_target_evaluation_network'](params, (5, 3), seed=123)
        self.assertIs(result, environment)
        self.assertIs(factory.call_args.args[0], params)
        self.assertEqual(factory.call_args.kwargs, dict(num_interactions=0, num_stas=5,
                         num_aps=3, beta=.07, evaluation_duration=10.))
        self.assertEqual(environment.stas[0].CCA_threshold, -82.)
        self.assertEqual(environment.aps[0].CCA_threshold, -82.)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_before[1])
        self.assertEqual(random.getstate(), python_before)

    def test_frozen_adapter_loads_only_final_target_qdb_on_copy_of_shared_network(self):
        environment = SimpleNamespace(num_stas=5, num_aps=3, time_step=.01,
                                      response_time=.07075, scenario_duration=10.)
        qdb = SimpleNamespace(approximate_rewards=False)
        result = {'target_class': (5, 3), 'qdb': qdb}
        agent = SimpleNamespace(architecture='DQA', device=torch.device('cpu'),
                                select_action=Mock(return_value=2))
        frozen_factory = Mock(return_value=agent)
        def evaluate(env, times, selector, **kwargs):
            self.assertIsNot(env, environment)
            self.assertEqual(len(times), 1000)
            self.assertEqual(times[0], 0.)
            self.assertLess(times[-1], 10.)
            self.assertEqual(kwargs['end_time'], 10.)
            self.assertEqual(kwargs['seed'], 1043)
            self.assertAlmostEqual(kwargs['response_times'][1], .07075)
            self.assertEqual(selector(np.zeros(5), 0.), 2)
            return {'window_mean_throughput_mbps': 5.}
        evaluator = Mock(side_effect=evaluate)
        for stub in (patch('network_evaluation._frozen_agent', frozen_factory),
                     patch('fixed_cluster._evaluate_policy', evaluator)):
            stub.start()
            self.addCleanup(stub.stop)
        measured = self.scope['evaluate_threshold_experiment'](result, environment, progress=False)
        self.assertEqual(measured['window_mean_throughput_mbps'], 5.)
        args = frozen_factory.call_args.args
        self.assertIs(args[2], qdb)
        self.assertEqual(args[1], (5, 3))
        self.assertIsNot(args[0], environment)
        self.assertFalse(agent.select_action.call_args.kwargs['exploration'])
        self.assertEqual(qdb.__dict__, {'approximate_rewards': False})
        result['target_class'] = (3, 3)
        with self.assertRaisesRegex(ValueError, 'target MDP class'):
            self.scope['evaluate_threshold_experiment'](result, environment)
        result['target_class'] = (5, 3)
        qdb.approximate_rewards = True
        with self.assertRaisesRegex(ValueError, 'true training'):
            self.scope['evaluate_threshold_experiment'](result, environment)

    def test_shared_generator_supports_zero_training_interactions(self):
        from fixed_cluster import fixed_mobile_cluster
        params = {'time_step': .01, 'area_sides': (50., 50.),
                  'channel_freqs': {38: 5.19}, 'ap_base_params': {}, 'alpha_6': .05,
                  'sta_base_params': {'data_rates': [10, 30, 50]},
                  'python_radio_model': 'ns3_matched',
                  'ns3': {'reference_loss_db': 46.75, 'path_loss_exponent': 2., 'noise_figure_db': 7.}}
        stas = [SimpleNamespace(next_mobility_time=float('inf'), ensure_position_at=Mock())
                for _ in range(5)]
        aps = [SimpleNamespace(cluster_membership_history={}) for _ in range(3)]
        env = SimpleNamespace()
        # Stub physical node construction: test clocks/counts without generating a scenario.
        with patch.multiple('fixed_cluster',
                            regions_from_params=Mock(return_value=SimpleNamespace(sample=lambda: (0, 1, 0, 1))),
                            field_from_params=Mock(return_value=object()),
                            uniform_AP_placement=Mock(return_value=np.zeros((3, 2))),
                            AP=Mock(side_effect=aps), STA=Mock(side_effect=stas),
                            Cluster_Environment=Mock(return_value=env)):
            actual, times = fixed_mobile_cluster(params, 0, 5, 3, evaluation_duration=10.)
        self.assertIs(actual, env)
        self.assertEqual(times[0], 0.)
        self.assertEqual(times[-1], 10.)
        self.assertEqual(len(times), 1001)
        self.assertAlmostEqual(env.response_time, .01 + 3**5 / 4000)
        self.assertEqual(env.scenario_duration, 10.)
        for ap in aps:
            self.assertEqual(ap.python_radio_config, params['ns3'])
        for sta in stas:
            sta.ensure_position_at.assert_called_once_with(10.)

    def test_shared_fallback_protects_target_membership_between_responses(self):
        class STA:
            def __init__(self, identifier):
                self.sta_id = identifier
                self.connected_ap = None
            def is_active(self, t): return True
            def get_position(self, t): return np.zeros(2)
            def assign_to_ap(self, ap, t): self.connected_ap = ap

        ap = SimpleNamespace(ap_id=2, position=np.zeros(2), cluster_membership_history={0: 0},
                             is_active=lambda t: True, calculate_rssi=lambda xy: -40.)
        target = SimpleNamespace(MDP_class=(5, 3), controlled_stas=[0], first_decision_time=0.,
                                 upload_instant=1., membership_end_time=3.)
        scenario = {'simulation_params': {'time_step': 1.}, 'APs': [ap],
                    'subcontrollers_agents': {(0, 0, 0): target},
                    'decision_times_dict': {0.: [], 1.: [], 2.: [], 3.: [], 4.: []}}
        stas = [STA(0), STA(1)]
        fallback = self.scope['single_class_fallback'](scenario, (5, 3), -82.)
        self.assertEqual(fallback(2., stas, [ap]), [(1, 2)])
        self.assertIsNone(stas[0].connected_ap)
        self.assertEqual(fallback(3., stas, [ap]), [(0, 2), (1, 2)])
        self.assertEqual(fallback(3.5, stas, [ap]), [])
        self.assertTrue(all(n.CCA_threshold == -82. for n in (*stas, ap)))

    def test_evaluation_table_keeps_three_policies_without_extra_figures(self):
        def metrics(rate, fairness):
            return {'evaluation_start_time': 100., 'evaluation_end_time': 110.,
                    'window_mean_throughput_mbps': rate, 'mean_jain_index': fairness}
        scope = dict(pd=pd, plt=plt, display=lambda x: None,
                     training_result_1={'threshold': 0.}, training_result_2={'threshold': 200.},
                     evaluation_1={'RAPSOVA': metrics(15., .8), 'Max-RSSI': metrics(10., .6)},
                     evaluation_2={'RAPSOVA': metrics(12., .7), 'Max-RSSI': metrics(10., .6)})
        before = set(plt.get_fignums())
        with patch.object(plt, 'show'):
            exec(compile(self.cells['exp1-evaluation-plots'], 'plots', 'exec'), scope)
        self.assertEqual(set(plt.get_fignums()), before)
        self.assertEqual(scope['evaluation_table']['Mean throughput (Mbps/STA)'].tolist(), [15., 12., 10.])


if __name__ == '__main__':
    unittest.main()

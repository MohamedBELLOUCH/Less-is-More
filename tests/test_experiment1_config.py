"""Check notebook configuration with stubs, without generating or training."""

import ast
import copy
import json
import pickle
from datetime import datetime
from pathlib import Path
from numbers import Integral, Real
import random
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import os

import numpy as np
import pandas as pd
import torch

from ap_activation import validate_ap_means
from cluster_environment import _validate_beta
from scenario_duration import duration_parameters, validate_scenario_duration
from architectures import class_architectures
from spatial_reuse_dqn.scheduling import validate_sr_parameters
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from response_timing import RESPONSE_TIME_MODEL
from sta_arrivals import validate_sta_means
from simulation import simulate_collaboration
from python_radio import radio_config_from_params
from experiment_analysis import single_class
from experiment_pipeline import Generate, Simulate
from experiment_analysis.single_class import load_or_generate_experiment_scenario


ROOT = Path(__file__).resolve().parents[1]


class ExperimentConfigTests(unittest.TestCase):
    def setUp(self):
        notebook = json.loads((ROOT / 'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
        self.cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'simulation_parameters.json'
        self.config = json.loads((ROOT / 'Experiment 1/simulation_parameters.json').read_text())
        # These existing cache/config tests exercise the retained Python path.
        # Packet runtime validation has separate ns-3 contract tests.
        self.config['radio_backend'] = 'python'
        self.save()
        self.scope = dict(globals(), PARAMETERS_PATH=self.path, PROJECT_ROOT=Path(self.temp.name),
                          TRAINING_BACKEND='python', EVALUATION_BACKEND='ns3')
        self.define_functions('experiment-1-parameters')
        self.define_functions('exp1-scenario-cache')
        generator_patch = patch.object(single_class, 'generate_and_save_scenario',
            side_effect=lambda *args, **kwargs: self.scope['generate_and_save_scenario'](*args, **kwargs))
        generator_patch.start()
        self.addCleanup(generator_patch.stop)

    def save(self):
        self.path.write_text(json.dumps(self.config), encoding='utf-8')

    def define_functions(self, cell_id):
        tree = ast.parse(self.cells[cell_id])
        definitions = ast.Module(body=[node for node in tree.body
                                      if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom))], type_ignores=[])
        exec(compile(definitions, cell_id, 'exec'), self.scope)

    def test_loader_rereads_saved_json_and_validates_beta(self):
        first, _, _ = self.scope['load_experiment_parameters']()
        self.config.update(alpha_4=37.0, beta=0.025, seed=123)
        self.config['sta_base_params']['data_rates'] = [10, 30, 50]
        self.save()
        second, seed, target = self.scope['load_experiment_parameters']()
        self.assertEqual(second['alpha_4'], 37.0)
        self.assertEqual(second['beta'], .025)
        self.assertEqual(second['sta_base_params']['data_rates'], [10, 30, 50])
        self.assertEqual(seed, 123)
        self.assertEqual(target, (5, 3))
        self.assertEqual(second['simulation_time_horizon'], self.config['simulation_time_horizon'])
        self.assertNotIn('mdp_horizons', second)
        self.assertIsNot(first, second)
        self.config['beta'] = -1
        self.save()
        with self.assertRaises(ValueError):
            self.scope['load_experiment_parameters']()

    def test_training_choice_overrides_json_independently_of_evaluation(self):
        self.config['radio_backend'] = 'ns3'
        self.save()
        saved = self.path.read_bytes()
        with patch('ns3_backend.client.check_runtime') as runtime:
            first, _, _ = self.scope['load_experiment_parameters']()
            self.assertEqual(first['radio_backend'], 'python')
            runtime.assert_not_called()
            self.scope['EVALUATION_BACKEND'] = 'python'
            second, _, _ = self.scope['load_experiment_parameters']()
            self.assertEqual(first, second)
            self.scope['TRAINING_BACKEND'] = 'ns3'
            third, _, _ = self.scope['load_experiment_parameters']()
            self.assertEqual(third['radio_backend'], 'ns3')
            runtime.assert_called_once_with(third)
        self.assertEqual(self.path.read_bytes(), saved)
        self.scope['TRAINING_BACKEND'] = 'invalid'
        with self.assertRaisesRegex(ValueError, 'TRAINING_BACKEND'):
            self.scope['load_experiment_parameters']()

    def test_generation_cell_refreshes_stale_memory_using_stub_generator(self):
        self.scope['simulation_params'], _, _ = self.scope['load_experiment_parameters']()
        self.config.update(alpha_4=47.0, beta=.07, seed=124)
        self.save()

        def fake_generate(params, *, save):
            self.assertFalse(save)
            return self.dummy_scenario(params, save=save)

        generator = Mock(side_effect=fake_generate)
        self.scope['generate_and_save_scenario'] = generator
        exec(compile(self.cells['experiment-1-generation'], 'generation-cell', 'exec'), self.scope)
        passed = generator.call_args.args[0]
        self.assertEqual(passed['alpha_4'], 47.0)
        self.assertEqual(passed['beta'], .07)
        self.assertEqual(passed['simulation_time_horizon'], self.config['simulation_time_horizon'])
        self.assertEqual(self.scope['scenario']['experiment_seed'], 124)
        self.assertEqual(self.scope['SEED'], 124)

        # Editing the file again must block training even without reloading globals.
        self.define_functions('exp1-run-training')
        trainer = Mock()
        stub = patch.object(single_class, 'simulate_single_mdp_class', trainer)
        stub.start()
        self.addCleanup(stub.stop)
        self.scope.update(TRAINING_SEED=None, OMEGA=0., MAX_STEPS=None, FIXED_CCA_DBM=-82.)
        self.config['beta'] = .08
        self.save()
        with self.assertRaisesRegex(ValueError, 'JSON settings changed'):
            self.scope['run_threshold_experiment'](0.)
        trainer.assert_not_called()

    @staticmethod
    def dummy_scenario(params, *, save):
        return {'simulation_params': copy.deepcopy(params), 'stopping_reason': 'duration_reached',
                'decision_times_dict': {0.: [], params['simulation_time_horizon']: []}, 'APs': [],
                'stopping_time': params['simulation_time_horizon'],
                'generated_duration': params['simulation_time_horizon']}

    def test_cache_reuses_latest_and_refreshes_training_settings(self):
        params, seed, target = self.scope['load_experiment_parameters']()
        generate = Mock(side_effect=self.dummy_scenario)
        self.scope['generate_and_save_scenario'] = generate
        load = self.scope['load_or_generate_experiment_scenario']
        folder = Path(self.temp.name) / 'Scenario'
        first, path = load(params, seed, target, folder)
        self.assertTrue(path.is_file())
        self.assertEqual(len(list(folder.glob('*.pkl'))), 1)
        original_bytes = path.read_bytes()
        params['beta'] += .125
        params['python_radio_model'] = 'legacy'
        loaded, loaded_path = load(params, seed, target, folder)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(path, loaded_path)
        self.assertEqual(loaded['simulation_params']['beta'], params['beta'])
        self.assertEqual(loaded['simulation_params']['python_radio_model'], 'legacy')
        self.assertEqual(path.read_bytes(), original_bytes)
        self.assertIsNot(first, loaded)
        self.assertEqual(list(folder.glob('*.tmp')), [])

    def test_cache_rejects_generation_changes_and_checks_only_latest(self):
        params, seed, target = self.scope['load_experiment_parameters']()
        generate = Mock(side_effect=self.dummy_scenario)
        self.scope['generate_and_save_scenario'] = generate
        load = self.scope['load_or_generate_experiment_scenario']
        folder = Path(self.temp.name) / 'Scenario'
        _, first_path = load(params, seed, target, folder)
        different = copy.deepcopy(params)
        different['alpha_4'] += 1
        load(different, seed, target, folder)
        # An older file matches, but the newest file does not: generate again.
        _, new_path = load(params, seed, target, folder)
        self.assertEqual(generate.call_count, 3)
        self.assertNotEqual(new_path, first_path)
        self.assertTrue(first_path.exists())
        load(params, seed + 1, target, folder)
        params['simulation_time_horizon'] += 1
        load(params, seed + 1, target, folder)
        params['sta_base_params']['data_rates'] = [11, 31, 51]
        load(params, seed + 1, target, folder)
        self.assertEqual(generate.call_count, 6)
        params['sr_upload_frequency'] += 1
        load(params, seed + 1, target, folder)
        self.assertEqual(generate.call_count, 7)

    def test_incomplete_scenario_is_not_saved(self):
        params, seed, target = self.scope['load_experiment_parameters']()
        candidate = self.dummy_scenario(params, save=False)
        candidate['stopping_time'] = params['simulation_time_horizon'] - 1
        self.scope['generate_and_save_scenario'] = Mock(return_value=candidate)
        folder = Path(self.temp.name) / 'Scenario'
        with self.assertRaisesRegex(RuntimeError, 'not cached'):
            self.scope['load_or_generate_experiment_scenario'](params, seed, target, folder)
        self.assertEqual(list(folder.glob('*.pkl')), [])

    def test_notebook_threshold_requires_only_finite_real_values(self):
        self.define_functions('exp1-training-implementation')
        for target, kwargs in [('class_architectures', {'return_value': {(5, 3): 'DQA'}}),
                               ('decision_times', {'side_effect': RuntimeError('validation passed')})]:
            stub = patch.object(single_class, target, **kwargs)
            stub.start()
            self.addCleanup(stub.stop)
        scenario = {'simulation_params': {}, 'sr_schedule_version': SR_SCHEDULE_VERSION}
        # Stop immediately after validation: no simulator or learner is invoked.
        for value in (-100., 0., 21., 1e100):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, 'validation passed'):
                self.scope['Simulate'](scenario, threshold=value)
        for value in (np.nan, np.inf, -np.inf, True, '30'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite real number'):
                self.scope['Simulate'](scenario, threshold=value)

    def test_beta_reaches_environment_before_first_interaction_without_learning(self):
        key = (0, 0, 0)
        scenario = {'simulation_params': {'controller_capacity': (2, 2), 'beta': .037},
                    'STAs': [], 'APs': [], 'subcontrollers_agents': {key: SimpleNamespace(MDP_class=(2, 2))},
                    'decision_times_dict': {0.: [key]}, 'Free_STAs': {},
                    'Clusters': {0: {0: {0: ([0, 1], [0, 1])}}}}
        observed = []
        agent = SimpleNamespace(MDP_class=(2, 2), first_decision_time=0., upload_instant=1.,
                                cumulative_rewards_history=[], local_environment=None)
        agent.initialize = lambda *args, **kwargs: setattr(agent, 'local_environment', SimpleNamespace(beta=.1))
        agent.interact = lambda t: observed.append(agent.local_environment.beta)
        with patch('simulation.convert_subcontroller', return_value=agent), patch('simulation.QDBMS'):
            simulate_collaboration(scenario, raw=True, progress=False)
        self.assertEqual(observed, [.037])


if __name__ == '__main__':
    unittest.main()

"""Cache and model snapshot tests; no scenario generation or model training."""

import ast
import copy
import json
import pickle
from pathlib import Path
import tempfile
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiment_cache import (training_signature, load_or_train, save_training_snapshot,
                              _function_digest)
from qdb import QDBMS


def example_training_function(value):
    return value + 1


class ExperimentCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'simulation.py').write_text('VERSION = 1\n')
        self.params = {'beta': .1, 'controller_capacity': (5, 3)}
        self.scenario = {'simulation_params': self.params,
                         'decision_times_dict': {0.: [], 1.: []},
                         'trajectory': np.array([[1., 2.], [3., 4.]])}
        self.options = dict(threshold=0., omega=0., max_steps=None, fixed_cca_dbm=-82.,
                            seed=42, project_root=self.root, functions=(example_training_function,))

    def signature(self, **changes):
        return training_signature(self.scenario, self.params, (5, 3), **dict(self.options, **changes))

    def result(self):
        return {'qdb': SimpleNamespace(QDB={(5, 3): torch.tensor([1., 2.])}),
                'history': [{'Q_local': 3.}], 'qdb_quality_history': [],
                'training_steps': 2, 'training_end_time': 1., 'threshold': 0.}

    def test_exact_match_loads_without_training_and_returns_independent_models(self):
        train = Mock(side_effect=self.result)
        signature = self.signature()
        first = load_or_train(signature, self.root / 'cache', train)
        self.assertFalse(first['training_cache_hit'])
        first['qdb'].QDB[5, 3][0] = 999.
        first['history'].clear()
        loaded = load_or_train(signature, self.root / 'cache', train)
        self.assertEqual(train.call_count, 1)
        self.assertTrue(loaded['training_cache_hit'])
        torch.testing.assert_close(loaded['qdb'].QDB[5, 3], torch.tensor([1., 2.]))
        self.assertEqual(loaded['history'], [{'Q_local': 3.}])
        self.assertEqual(list((self.root / 'cache').glob('*.tmp')), [])

    def test_relevant_changes_invalidate_but_serialization_and_full_limit_aliases_do_not(self):
        original = self.signature()
        self.scenario = pickle.loads(pickle.dumps(self.scenario))
        self.assertEqual(self.signature(), original)
        self.assertEqual(self.signature(max_steps=-1), original)
        self.assertEqual(self.signature(max_steps=100), original)
        for changed in ({'threshold': 1.}, {'omega': .2}, {'max_steps': 1},
                        {'fixed_cca_dbm': -80.}, {'seed': 43}):
            with self.subTest(changed=changed):
                self.assertNotEqual(self.signature(**changed), original)
        self.params['beta'] = .2
        self.assertNotEqual(self.signature(), original)
        self.params['beta'] = .1
        self.scenario['trajectory'][0, 0] += 1
        self.assertNotEqual(self.signature(), original)
        self.scenario['trajectory'][0, 0] -= 1
        (self.root / 'simulation.py').write_text('VERSION = 2\n')
        self.assertNotEqual(self.signature(), original)

    def test_notebook_execution_counter_does_not_change_function_identity(self):
        functions = []
        for filename, padding in [('cell-1', ''), ('cell-99', '\n\n')]:
            scope = {}
            exec(compile(padding + 'def f(x):\n    return x + 1\n', filename, 'exec'), scope)
            functions.append(scope['f'])
        self.assertEqual(_function_digest(functions[0]), _function_digest(functions[1]))

    def test_threshold_changes_train_and_corrupt_cache_is_not_a_hit(self):
        train = Mock(side_effect=self.result)
        first = load_or_train(self.signature(), self.root / 'cache', train)
        load_or_train(self.signature(threshold=1.), self.root / 'cache', train)
        self.assertEqual(train.call_count, 2)
        Path(first['training_cache_path']).write_bytes(b'incomplete snapshot')
        recovered = load_or_train(self.signature(), self.root / 'cache', train)
        self.assertFalse(recovered['training_cache_hit'])
        self.assertEqual(train.call_count, 3)

    def test_failed_training_is_never_saved(self):
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            load_or_train(self.signature(), self.root / 'cache', Mock(side_effect=RuntimeError('failed')))
        self.assertFalse((self.root / 'cache').exists())

    def test_notebook_runner_uses_cache_before_invoking_training(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] /
                               'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
        cell = next(c for c in notebook['cells'] if c['id'] == 'exp1-run-training')
        nodes = [n for n in ast.parse(''.join(cell['source'])).body
                 if isinstance(n, (ast.FunctionDef, ast.ImportFrom))]
        calls = []
        def trainer(scenario, **kwargs):
            calls.append(kwargs)
            result = self.result()
            result['uploads'] = 0
            return result
        self.scenario.update(experiment_seed=42, experiment_target_class=(5, 3))
        scope = dict(copy=copy, random=random, np=np, torch=torch,
                     scenario=self.scenario, PROJECT_ROOT=self.root,
                     TRAINING_SEED=None, OMEGA=0., MAX_STEPS=None, FIXED_CCA_DBM=-82.,
                     load_experiment_parameters=lambda: (self.params, 42, (5, 3)),
                     simulate_single_mdp_class=trainer, single_class_fallback=example_training_function,
                     generation_signature=lambda params, seed: {'seed': seed})
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'runner-cell', 'exec'), scope)
        with patch('experiment_analysis.single_class.simulate_single_mdp_class', side_effect=trainer):
            first = scope['run_threshold_experiment'](0.)
            second = scope['run_threshold_experiment'](0.)
        self.assertEqual(len(calls), 1)
        self.assertFalse(first['training_cache_hit'])
        self.assertTrue(second['training_cache_hit'])
        self.assertIsNot(first['qdb'], second['qdb'])

    def test_snapshots_preserve_all_architectures_including_aql_proposal(self):
        for architecture in ('DQN', 'DQA', 'AQL'):
            with self.subTest(architecture=architecture):
                qdb = QDBMS(2, 2, architecture=architecture)
                original = copy.deepcopy(qdb.QDB[2, 2][0][0])
                result = self.result()
                result.update(qdb=qdb, frozen_evaluation={'not part of training snapshot': True})
                folder = self.root / architecture
                save_training_snapshot(result, folder)
                for value in qdb.QDB[2, 2][0][0].values():
                    value.zero_()
                loaded = torch.load(folder / 'qdb.pt', map_location='cpu', weights_only=False)
                restored = torch.load(folder / 'training_result.pt', map_location='cpu', weights_only=False)
                self.assertEqual(loaded.architectures[2, 2], architecture)
                self.assertNotIn('frozen_evaluation', restored)
                for key, tensor in original.items():
                    torch.testing.assert_close(loaded.QDB[2, 2][0][0][key], tensor)
                    torch.testing.assert_close(restored['qdb'].QDB[2, 2][0][0][key], tensor)
                if architecture == 'AQL':
                    self.assertTrue(any(k.startswith('proposal.') for k in original))
                    self.assertTrue(any(k.startswith('critic.') for k in original))


if __name__ == '__main__':
    unittest.main()

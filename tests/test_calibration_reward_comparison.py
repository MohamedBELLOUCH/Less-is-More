"""Verify the notebook's Xi-driven OU comparison without any WLAN training."""

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NOTEBOOK = Path(__file__).resolve().parents[1] / 'Experiment 5/RAPSOVA.ipynb'


def comparison_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return {c['id']: ''.join(c['source']) for c in notebook['cells']
            if c.get('id', '').startswith('rapsova-comparison-') and c['cell_type'] == 'code'}


def matrix(rate=.4, equilibrium=100., volatility=2., first_reward=60.):
    # Incoming row (0, 0, 2, 5): all four predictions come from Xi's alpha_1 row.
    xi = np.zeros((4, 4))
    xi[2] = np.r_[np.log([rate, equilibrium, volatility]), first_reward] / 2.
    return xi


class CalibrationRewardComparisonTests(unittest.TestCase):
    def setUp(self):
        self.cells = comparison_cells()
        self.namespace = {'np': np}
        exec(self.cells['rapsova-comparison-simulation'], self.namespace)
        from functools import partial
        self.simulate = partial(self.namespace['Predict'], protocol='rewards')
        self.addCleanup(plt.close, 'all')

    def test_exact_ou_moments_shape_and_predicted_initial_value(self):
        result = self.simulate(matrix(), [0, 0, 2, 5], 5, n_paths=40000, seed=17)
        self.assertEqual(result['paths'].shape, (40000, 5))
        np.testing.assert_array_equal(result['paths'][:, 0], np.full(40000, 60.))
        t = np.arange(5)
        expected_mean = 100 + (60-100)*np.exp(-.4*t)
        expected_variance = 2**2 / (2*.4) * (1-np.exp(-2*.4*t))
        np.testing.assert_allclose(result['mean'], expected_mean, atol=.04, rtol=0)
        np.testing.assert_allclose(result['paths'].var(axis=0), expected_variance, rtol=.025, atol=1e-12)
        np.testing.assert_allclose(result['predicted_parameters'], [.4, 100, 2, 60])
        np.testing.assert_array_equal(result['lower'], np.quantile(result['paths'], .05, axis=0))
        np.testing.assert_array_equal(result['upper'], np.quantile(result['paths'], .95, axis=0))

    def test_seed_is_repeatable_isolated_and_preserves_negative_start(self):
        xi, features = matrix(first_reward=-10), np.array([0., 0., 2., 5.])
        original_xi, original_features = xi.copy(), features.copy()
        state = pickle.dumps(np.random.get_state())
        first = self.simulate(xi, features, 3, n_paths=20, seed=12)
        second = self.simulate(xi, features, 3, n_paths=20, seed=12)
        np.testing.assert_array_equal(first['paths'], second['paths'])
        np.testing.assert_array_equal(first['paths'][:, 0], np.full(20, -10.))
        self.assertEqual(state, pickle.dumps(np.random.get_state()))
        np.testing.assert_array_equal(xi, original_xi)
        np.testing.assert_array_equal(features, original_features)

    def test_extreme_reversion_and_invalid_predictions(self):
        slow = self.simulate(matrix(rate=1e-14), [0, 0, 2, 5], 2, n_paths=40000, seed=3)
        self.assertAlmostEqual(slow['paths'][:, 1].var(), 4., delta=.08)
        fast = self.simulate(matrix(rate=1e6), [0, 0, 2, 5], 2, n_paths=1000, seed=3)
        self.assertTrue(np.isfinite(fast['paths']).all())
        self.assertAlmostEqual(fast['mean'][1], 100., delta=.001)
        for episode_count, paths in [(0, 10), (2, 0), (True, 3)]:
            with self.assertRaises(ValueError):
                self.simulate(matrix(), [0, 0, 2, 5], episode_count, n_paths=paths)
        # Extreme rates now use the approved log-space exact transition.
        # A parameter can overflow/underflow while its reward remains finite.
        for extreme_log in (800., -1000.):
            xi = matrix()
            xi[2, 0] = extreme_log / 2
            result = self.simulate(xi, [0, 0, 2, 5], 3)
            self.assertTrue(np.isfinite(result['paths']).all())
            self.assertEqual(result['log_ou_parameters'][0], extreme_log)

    def test_saved_result_loading_comparison_and_plots_never_train(self):
        visits = [{'X': [0, 0, 2, 5], 'episode_rewards': np.arange(length) + 90., 'depth': q}
                  for q, length in enumerate((4, 6, 3))]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / 'Results/n5_m3/synthetic-fit'
            directory.mkdir(parents=True)
            np.savez(directory / 'calibration.npz', Xi=matrix(), X=[v['X'] for v in visits])
            metadata = {'schema': 'rapsova_log_ou_no_intercept_v1', 'target_class': [5, 3],
                        'signature': 'synthetic-fit', 'parameters': {'radio_backend': 'python'}}
            (directory/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            with (directory/'checkpoint.pkl').open('wb') as handle:
                pickle.dump({'signature': 'synthetic-fit', 'branches': [{'visits': visits}]}, handle)
            namespace = dict(self.namespace, Path=Path, pickle=pickle, pd=pd, plt=plt,
                             CALIBRATION_DIR=Path(temp), display=lambda *args: None,
                             run_calibration=lambda *args, **kwargs: self.fail('Comparison must not train'))
            exec(self.cells['rapsova-comparison-controls'], namespace)
            exec(self.cells['rapsova-comparison-load'], namespace)
            self.assertEqual(namespace['comparison_directory'], directory)
            exec(self.cells['rapsova-comparison-data'], namespace)
            self.assertEqual(len(namespace['reward_comparison_table']), 3)
            for q, visit in enumerate(visits):
                comparison = namespace['reward_comparisons'][0, q]
                np.testing.assert_array_equal(comparison['observed'], visit['episode_rewards'])
                self.assertEqual(comparison['paths'].shape, (1, len(visit['episode_rewards'])))
                self.assertEqual(comparison['mean'][0], 60.)  # Actual first reward is 90.
            with patch.object(plt, 'show'):
                exec(self.cells['rapsova-comparison-plots'], namespace)
            self.assertEqual(len(plt.get_fignums()), 1)
            overlay = plt.figure(plt.get_fignums()[0])
            self.assertEqual(len(overlay.axes), 1)
            actual, simulated = overlay.axes[0].lines
            np.testing.assert_array_equal(actual.get_xdata(), np.arange(1, 14))
            np.testing.assert_array_equal(actual.get_ydata(), np.concatenate([v['episode_rewards'] for v in visits]))
            np.testing.assert_array_equal(simulated.get_ydata(), np.concatenate([
                namespace['reward_comparisons'][0, q]['paths'][0] for q in range(3)]))
            # Each visit includes its predicted starting reward exactly once.
            np.testing.assert_array_equal(simulated.get_ydata()[[0, 4, 10]], [60., 60., 60.])
            self.assertEqual(actual.get_label(), 'Recorded training trajectory')
            self.assertEqual(simulated.get_label(), 'Xi-simulated trajectory')
            self.assertEqual(overlay.axes[0].get_title(), 'RAPSOVA calibration: class (5, 3), breadth run 1')
            # Validate that a directory for a different class cannot be mixed in.
            namespace['COMPARISON_CLASS'] = (3, 3)
            namespace['COMPARISON_RESULT_DIR'] = directory
            with self.assertRaisesRegex(ValueError, 'COMPARISON_CLASS'):
                exec(self.cells['rapsova-comparison-load'], namespace)


if __name__ == '__main__':
    unittest.main()

"""AP on/off periods are exponential in seconds, independent of the STA grid."""

import itertools
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ap_activation import APActivation, ap_activation_intervals
from scenario_generation import scenario_initialization, decision_times
from scenario_horizons import NetworkTimeline
from test_scenario_horizons import parameters
from utils import uniform_AP_placement


class APActivationTests(unittest.TestCase):
    def test_start_active_alternation_and_exact_boundaries(self):
        rng = Mock()
        rng.exponential.side_effect = [2., 3., 5., 7.]
        process = APActivation(20, 30, rng)
        self.assertTrue(process.advance(0))
        self.assertTrue(process.advance(1.99))
        self.assertFalse(process.advance(2))
        self.assertTrue(process.advance(5))
        self.assertFalse(process.advance(10))
        self.assertEqual(process.intervals, [[0., 2.], [5., 10.]])
        self.assertEqual([c.kwargs['scale'] for c in rng.exponential.call_args_list],
                         [20, 30, 20, 30])

    def test_sample_means_match_alpha_parameters(self):
        process = APActivation(40, 7, np.random.default_rng(724))
        for _ in range(40000):
            process.advance(process.next_change)
        intervals = np.asarray(process.intervals)
        self.assertAlmostEqual(np.mean(intervals[:, 1] - intervals[:, 0]), 40, delta=1.2)
        self.assertAlmostEqual(np.mean(intervals[1:, 0] - intervals[:-1, 1]), 7, delta=.21)

    def test_sampling_grid_does_not_change_periods(self):
        first = APActivation(2, 3, np.random.default_rng(20))
        second = APActivation(2, 3, np.random.default_rng(20))
        first.advance(50)
        for t in np.linspace(0, 50, 501):
            second.advance(t)
        self.assertEqual(first.intervals, second.intervals)

    def test_fixed_time_intervals_keep_complete_sampled_periods(self):
        rng = Mock()
        rng.exponential.side_effect = [2., 3., 5.]
        self.assertEqual(ap_activation_intervals(6, 20, 30, rng),
                         [[0., 2.], [5., 10.]])

    def test_timeline_includes_subgrid_ap_transitions(self):
        params = parameters()
        params.update(N_APs=2, alpha_2=2, alpha_3=3, alpha_4=100)
        with patch('numpy.random.exponential', side_effect=lambda scale: scale / 10):
            timeline = NetworkTimeline(params, uniform_AP_placement)
            snapshots = list(itertools.islice(iter(timeline), 4))
        np.testing.assert_allclose([t for t, _, _ in snapshots], [0, .2, .5, .7])
        self.assertEqual([len(aps) for _, _, aps in snapshots], [2, 0, 2, 0])
        self.assertEqual(timeline.covered_until, 1)
        for t, _, active_aps in snapshots:
            self.assertEqual([ap for ap in timeline.aps if ap.is_active(t)], active_aps)

    def test_fixed_time_generation_uses_alpha_means_and_transition_instants(self):
        params = parameters()
        params.update(simulation_time_horizon=2, N_APs=2)
        params.pop('mdp_horizons', None)
        with patch('numpy.random.exponential', side_effect=lambda scale: .25):
            stas, aps = scenario_initialization(params)
        self.assertTrue(all(ap.is_active(0) for ap in aps))
        self.assertTrue(all(not ap.is_active(.25) for ap in aps))
        times, _, _, _, _ = decision_times(stas, aps, params)
        self.assertIn(.25, times)
        self.assertIn(.5, times)

    def test_invalid_means_are_rejected(self):
        for value in [0, -1, np.nan, np.inf, True, '4000']:
            for means in [(value, 2), (2, value)]:
                with self.subTest(means=means), self.assertRaises(ValueError):
                    APActivation(*means)

    def test_default_mean_conversion_from_geometric_periods(self):
        old_time_step = .01
        old_probability = .01 / 4000
        self.assertAlmostEqual(old_time_step / old_probability, 4000)


if __name__ == '__main__':
    unittest.main()

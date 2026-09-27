"""Poisson STA arrivals with independent exponential lifetimes."""

import itertools
import unittest
from unittest.mock import Mock, patch

import numpy as np

from nodes import STA
from scenario_generation import scenario_initialization, decision_times
from scenario_horizons import NetworkTimeline, validate_mdp_horizons
from sta_arrivals import STAArrivals
from test_scenario_horizons import parameters
from utils import uniform_AP_placement


class STAArrivalTests(unittest.TestCase):
    def test_arrivals_do_not_wait_for_departures(self):
        rng = Mock()
        rng.exponential.side_effect = [2., 10., 3., 20., 4.]
        process = STAArrivals(40, 1000, rng)
        self.assertEqual(process.next_arrival, 2)
        self.assertEqual(process.pop_next(), (2, 10))
        self.assertEqual(process.pop_next(), (5, 20))
        self.assertEqual(process.next_arrival, 9)
        self.assertEqual([c.kwargs['scale'] for c in rng.exponential.call_args_list],
                         [40, 1000, 40, 1000, 40])

    def test_sample_means_and_independent_sojourns(self):
        process = STAArrivals(40, 1000, np.random.default_rng(927))
        samples = np.array([process.pop_next() for _ in range(20000)])
        gaps = np.diff(np.r_[0, samples[:, 0]])
        self.assertAlmostEqual(gaps.mean(), 40, delta=1.2)
        self.assertAlmostEqual(samples[:, 1].mean(), 1000, delta=30)
        self.assertLess(abs(np.corrcoef(gaps, samples[:, 1])[0, 1]), .04)

    def test_arrival_count_has_poisson_mean_and_variance(self):
        rng = np.random.default_rng(901)
        counts = []
        for _ in range(2000):
            process = STAArrivals(4, 10, rng)
            count = 0
            while process.next_arrival < 40:
                process.pop_next()
                count += 1
            counts.append(count)
        self.assertAlmostEqual(np.mean(counts), 10, delta=.3)
        self.assertAlmostEqual(np.var(counts), 10, delta=1)

    def test_timeline_records_exact_arrivals_and_departures(self):
        params = parameters()
        params.update(alpha_2=100, alpha_3=100, alpha_4=1, alpha_5=2,
                      time_step=1)
        def draw(scale):
            return {100: 100., 1: .2, 2: .35}.get(scale, 100.)
        with patch('numpy.random.exponential', side_effect=draw):
            timeline = NetworkTimeline(params, uniform_AP_placement)
            snapshots = list(itertools.islice(iter(timeline), 6))
        np.testing.assert_allclose([t for t, _, _ in snapshots], [0, .2, .4, .55, .6, .75])
        self.assertEqual([[sta.sta_id for sta in stas] for _, stas, _ in snapshots],
                         [[], [0], [0, 1], [1], [1, 2], [2]])
        for t, active, _ in snapshots:
            self.assertEqual([sta for sta in timeline.stas if sta.is_active(t)], active)
        self.assertTrue(all(np.isclose(sta.sojourn_period, .35) for sta in timeline.stas))

    def test_population_is_uncapped(self):
        params = parameters()
        params.update(alpha_2=100, alpha_3=100, alpha_4=1, alpha_5=100)
        self.assertNotIn('N_STAs', params)
        validate_mdp_horizons(params)
        with patch('numpy.random.exponential', side_effect=lambda scale: .01 if scale == 1 else 100):
            timeline = NetworkTimeline(params, uniform_AP_placement)
            snapshots = list(itertools.islice(iter(timeline), 11))
        self.assertEqual(len(snapshots[-1][1]), 10)
        self.assertEqual(len({sta.sta_id for sta in timeline.stas}), 10)

    def test_lazy_trajectory_does_not_shorten_sampled_lifetime(self):
        sta = STA(0, .25, 1000, (0, 10, 0, 10), [10], .01, .9,
                  trajectory_horizon=0)
        self.assertEqual(len(sta.trajectory), 1)
        sta.ensure_trajectory(.03)
        self.assertEqual(len(sta.trajectory), 4)
        self.assertEqual(sta.sojourn_period, 1000)
        self.assertTrue(sta.is_active(999))

    def test_fixed_time_generation_preserves_full_sojourn_and_events(self):
        params = parameters()
        params.update(simulation_time_horizon=1., alpha_2=100, alpha_3=100,
                      alpha_4=1, alpha_5=2, time_step=1)
        def draw(scale):
            return {100: 100., 1: .2, 2: .35}.get(scale, 100.)
        with patch('numpy.random.exponential', side_effect=draw):
            stas, aps = scenario_initialization(params)
        np.testing.assert_allclose([s.arrival_time for s in stas], [.2, .4, .6, .8])
        self.assertAlmostEqual(stas[-1].sojourn_period, .35)
        self.assertGreater(stas[-1].arrival_time + stas[-1].sojourn_period, 1)
        times, _, _, _, _ = decision_times(stas, aps, params)
        for sta in stas:
            self.assertIn(sta.arrival_time, times)
            departure = sta.arrival_time + sta.sojourn_period
            if departure < 1:
                self.assertIn(departure, times)

    def test_invalid_means(self):
        for value in [0, -1, np.inf, np.nan, True, '40']:
            for means in [(value, 10), (10, value)]:
                with self.subTest(means=means), self.assertRaises(ValueError):
                    STAArrivals(*means)


if __name__ == '__main__':
    unittest.main()

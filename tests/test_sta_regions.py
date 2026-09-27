"""Per-STA region distribution, placement, confinement, and generator coverage."""

import itertools
import pickle
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mobility import STARegionSampler, GridMobility, HoldingTimeField
from scenario_generation import scenario_initialization
from scenario_horizons import NetworkTimeline
from simulation_parameters import default_simulation_params
from toy_scenarios import fixed_mobile_cluster
from utils import uniform_AP_placement


class STARegionTests(unittest.TestCase):
    def test_side_distribution_and_uniform_conditional_placement(self):
        sampler = STARegionSampler((0, 50, 0, 50), 5, 1, .1, np.random.default_rng(932))
        regions = np.array([sampler.sample() for _ in range(10000)])
        sides = regions[:, [1, 3]] - regions[:, [0, 2]]
        np.testing.assert_allclose(sides.mean(axis=0), [5, 5], atol=.035)
        np.testing.assert_allclose(sides.var(axis=0), [1, 1], atol=.04)
        self.assertLess(abs(np.corrcoef(sides.T)[0, 1]), .035)
        self.assertTrue(np.all((regions >= 0) & (regions <= 50)))
        fractions = regions[:, [0, 2]] / (50 - sides)
        np.testing.assert_allclose(fractions.mean(axis=0), [.5, .5], atol=.012)
        np.testing.assert_allclose(fractions.var(axis=0), [1/12, 1/12], atol=.004)

    def test_variance_is_converted_to_std_and_invalid_sides_are_redrawn(self):
        rng = Mock()
        rng.normal.side_effect = [np.array([-1., 5.]), np.array([60., 5.]), np.array([4., 6.])]
        rng.uniform.return_value = np.array([10., 20.])
        region = STARegionSampler((0, 50, 0, 50), 5, 4, .1, rng).sample()
        self.assertEqual(region, (10., 14., 20., 26.))
        self.assertEqual(rng.normal.call_count, 3)
        rng.normal.assert_called_with(5., 2., size=2)
        rng.uniform.assert_called_once()
        np.testing.assert_array_equal(rng.uniform.call_args.args[1], [46., 44.])

    def test_empty_or_isolated_grid_proposals_are_redrawn(self):
        rng = Mock()
        rng.normal.side_effect = [np.array([.05, .05]), np.array([5., 5.])]
        rng.uniform.side_effect = [np.array([.02, .02]), np.array([1.23, 10.])]
        region = STARegionSampler((0, 50, 0, 50), 5, 1, .5, rng).sample()
        self.assertEqual(region, (1.23, 6.23, 10., 15.))
        field = HoldingTimeField([[0, 0]], [.5], 10)
        walk = GridMobility(region, .5, field, rng=np.random.default_rng(123))
        walk.advance(1000)
        positions = np.array(list(walk.trajectory.values()))
        self.assertTrue(np.all((positions >= [1.23, 10.]) & (positions <= [6.23, 15.])))
        np.testing.assert_allclose(np.linalg.norm(np.diff(positions, axis=0), axis=1), .5)

    def test_zero_variance_and_seed_reproducibility(self):
        for variance in (0, 1):
            first = STARegionSampler((2, 52, 3, 53), 5, variance, .1, np.random.default_rng(80))
            second = STARegionSampler((2, 52, 3, 53), 5, variance, .1, np.random.default_rng(80))
            for _ in range(10):
                a, b = first.sample(), second.sample()
                self.assertEqual(a, b)
                if variance == 0:
                    np.testing.assert_allclose([a[1]-a[0], a[3]-a[2]], [5, 5])

    def test_invalid_parameters_fail_early(self):
        for value in [-1, np.nan, np.inf, True, '1']:
            with self.subTest(variance=value), self.assertRaises(ValueError):
                STARegionSampler((0, 50, 0, 50), 5, value, .1)
        for value in [0, -1, np.nan, np.inf, True, '5']:
            with self.subTest(mean=value), self.assertRaises(ValueError):
                STARegionSampler((0, 50, 0, 50), value, 1, .1)
        for area, mean in [((0, .05, 0, .05), 5), ((0, 1, 0, 1), 5), ((0, 50, 0, 50), .01)]:
            with self.subTest(area=area, mean=mean), self.assertRaises(ValueError):
                STARegionSampler(area, mean, 0, .1)

    def test_unlikely_parameter_combinations_have_bounded_retries(self):
        sampler = STARegionSampler((0, 1, 0, 1), 500, .01, .1, np.random.default_rng(4))
        with self.assertRaisesRegex(ValueError, '10000 attempts'):
            sampler.sample()

    def test_all_generators_use_individual_regions_and_preserve_them_on_replay(self):
        np.random.seed(140)
        params = default_simulation_params()
        params.update(N_APs=3, alpha_4=2., alpha_5=10., simulation_time_horizon=1.)
        def draw(scale):
            return .2 if scale == 2 else 10.
        with patch('numpy.random.exponential', side_effect=draw):
            stas, _ = scenario_initialization(params, uniform_AP_placement)
            timeline = NetworkTimeline(params, uniform_AP_placement)
            list(itertools.islice(timeline, 70))
        toy, _ = fixed_mobile_cluster(params, 300)
        for group in [stas, timeline.stas, toy.stas]:
            self.assertGreater(len(group), 1)
            self.assertEqual(len({sta.area for sta in group}), len(group))
            restored = pickle.loads(pickle.dumps(group))
            for sta, replay in zip(group, restored):
                self.assertEqual(sta.area, replay.area)
                np.testing.assert_array_equal(sta._mobility.area, sta.area)
                self.assertNotEqual(sta.area, (0, 50, 0, 50))
                xmin, xmax, ymin, ymax = sta.area
                self.assertTrue(0 <= xmin < xmax <= 50 and 0 <= ymin < ymax <= 50)
                for t, position in sta.trajectory.items():
                    self.assertTrue(np.all((position >= [xmin, ymin]) & (position <= [xmax, ymax])))
                    np.testing.assert_array_equal(replay.get_position(t), position)


if __name__ == '__main__':
    unittest.main()

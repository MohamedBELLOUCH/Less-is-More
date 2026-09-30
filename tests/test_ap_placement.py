"""AP placement count, clustering, boundary intensity, and generation paths."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from ap_placement import neyman_scott_AP_placement
from scenario_generation import scenario_initialization, decision_times
from scenario_horizons import NetworkTimeline, generate_class_limited_scenario
from test_scenario_horizons import parameters


class APPlacementTests(unittest.TestCase):
    def test_parent_intensity_offspring_law_and_outside_parent_contribution(self):
        rng = Mock()
        rng.poisson.side_effect = [2, np.array([2, 1])]
        rng.uniform.side_effect = [
            np.array([[-1., 5.], [9., 9.]]),  # One parent outside W.
            np.array([.5625, .5625, 1.]),  # Radii 1.5, 1.5, 2 for sigma=2.
            np.array([0., np.pi, 0.]),
        ]
        points = neyman_scott_AP_placement(30, (0, 10, 0, 10), 30, 2, rng)
        np.testing.assert_allclose(points, [[.5, 5.]])
        self.assertAlmostEqual(rng.poisson.call_args_list[0].args[0], 30 * 30 * 196 / 100)
        self.assertAlmostEqual(rng.poisson.call_args_list[1].args[0], 1 / 30)
        self.assertEqual(rng.poisson.call_args_list[1].kwargs['size'], 2)
        np.testing.assert_array_equal(rng.uniform.call_args_list[0].args[0], [-2, -2])
        np.testing.assert_array_equal(rng.uniform.call_args_list[0].args[1], [12, 12])

    def test_stationary_mean_at_edges_and_interior_and_random_count(self):
        rng = np.random.default_rng(209)
        counts = []
        quadrants = np.zeros((2, 2))
        edge_count = 0
        runs = 2500
        for _ in range(runs):
            points = neyman_scott_AP_placement(30, (0, 50, 0, 50), 30, 5, rng)
            self.assertTrue(np.all((points >= 0) & (points <= 50)))
            counts.append(len(points))
            quadrants += np.histogram2d(points[:, 0], points[:, 1], bins=[
                [0, 25, 50], [0, 25, 50]])[0]
            edge_count += np.count_nonzero(np.any((points < 5) | (points > 45), axis=1))
        self.assertAlmostEqual(np.mean(counts), 30, delta=.4)
        self.assertGreater(np.var(counts), 20)
        self.assertTrue(np.all(abs(quadrants / runs - 7.5) < .25))
        self.assertAlmostEqual(edge_count / runs, 30 * (1 - 40**2 / 50**2), delta=.3)

    def test_small_alpha_produces_greater_count_dispersion(self):
        variances = []
        for alpha in [.2, 30]:
            rng = np.random.default_rng(307)
            counts = [len(neyman_scott_AP_placement(30, (0, 50, 0, 50), alpha, 5, rng))
                      for _ in range(1500)]
            self.assertAlmostEqual(np.mean(counts), 30, delta=1)
            variances.append(np.var(counts))
        self.assertGreater(variances[0], 3 * variances[1])

    def test_seed_reproducibility_and_empty_shape(self):
        first = neyman_scott_AP_placement(30, (0, 50, 0, 50), 30, 5, np.random.default_rng(42))
        second = neyman_scott_AP_placement(30, (0, 50, 0, 50), 30, 5, np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(neyman_scott_AP_placement(
            .001, (0, 50, 0, 50), 1, 5, np.random.default_rng(42)).shape, (0, 2))

    def test_invalid_parameters(self):
        for index in [0, 2, 3]:
            for value in [0, -1, True, '30', np.nan, np.inf]:
                args = [30, (0, 50, 0, 50), 30, 5]
                args[index] = value
                with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                    neyman_scott_AP_placement(*args)
        for window in [(0, 0, 0, 50), (0, 50, 5, 0), (0, np.inf, 0, 50), (0, 50)]:
            with self.subTest(window=window), self.assertRaises(ValueError):
                neyman_scott_AP_placement(30, window, 30, 5)

    def test_both_generators_use_realized_count(self):
        params = parameters()
        params.update(simulation_time_horizon=0, N_APs=30, alpha_1=30, ap_placement_sigma=5)
        points = np.array([[1, 2], [3, 4], [5, 6]])
        with patch('ap_placement.neyman_scott_AP_placement', return_value=points) as sampler:
            timeline = NetworkTimeline(params)
            _, aps = scenario_initialization(params)
        self.assertEqual(sampler.call_count, 2)
        sampler.assert_called_with(30, (0, 10, 0, 10), 30, 5)
        for generated in (timeline.aps, aps):
            self.assertEqual([ap.ap_id for ap in generated], [0, 1, 2])
            np.testing.assert_array_equal([ap.position for ap in generated], points)

    def test_missing_classes_do_not_extend_fixed_duration(self):
        params = parameters()
        params['simulation_time_horizon'] = .01
        for count in (0, 1):
            with patch('ap_placement.neyman_scott_AP_placement', return_value=np.zeros((count, 2))) as sampler:
                scenario = generate_class_limited_scenario(params)
                self.assertEqual(scenario['stopping_time'], .01)
                self.assertTrue(all(value == 0 for value in scenario['mdp_observation_counts'].values()))
                sampler.assert_called_once()

    def test_empty_fixed_time_deployment_remains_valid(self):
        params = parameters()
        params.update(simulation_time_horizon=1, alpha_4=1, alpha_5=2)
        with patch('ap_placement.neyman_scott_AP_placement', return_value=np.empty((0, 2))), \
             patch('numpy.random.exponential', side_effect=lambda scale: scale):
            stas, aps = scenario_initialization(params)
        self.assertEqual(aps, [])
        times, _, agents, _, _ = decision_times(stas, aps, params)
        self.assertIn(0, times)
        self.assertEqual(agents, {})


if __name__ == '__main__':
    unittest.main()

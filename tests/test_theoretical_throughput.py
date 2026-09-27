"""Shannon link capacities and a single evaluation after the last training update."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from cluster_environment import Cluster_Environment
from simulation_parameters import default_simulation_params
from toy_scenarios import _evaluate_policy, compare_architectures, fixed_mobile_cluster
from utils import matrix_representation


class TheoreticalThroughputTests(unittest.TestCase):
    def test_window_throughput_averages_decisions_equally_and_retains_final_snapshot(self):
        env = self.fixture()
        env._get_state = Mock(return_value=np.r_[np.zeros(4), [10., 30.], np.zeros(2)])
        env.step = Mock(return_value=0.)
        env.connection_matrix = np.eye(2, dtype=int)
        measurements = np.array([[2., 6.], [8., 12.], [30., 42.]])
        env.get_theoretical_throughputs = Mock(side_effect=measurements)
        times = np.array([1., 1.1, 1.9])
        result = _evaluate_policy(env, times, lambda state, t: 0, seed=42,
                                  device=torch.device('cpu'), end_time=2.,
                                  name='Test', progress=False)
        np.testing.assert_array_equal(result['evaluation_mean_throughputs_mbps'], [4., 10., 36.])
        np.testing.assert_allclose(result['window_sta_throughputs_mbps'], [40./3., 20.])
        self.assertAlmostEqual(result['window_mean_throughput_mbps'], 50./3.)
        self.assertNotAlmostEqual(result['window_mean_throughput_mbps'],
                                  np.average([4., 10., 36.], weights=np.diff(np.r_[times, 2.])))
        self.assertEqual(result['mean_throughput_mbps'], 36.)
        np.testing.assert_array_equal(result['sta_throughputs_mbps'], [30., 42.])
        self.assertEqual(env.get_theoretical_throughputs.call_count, 3)

    def fixture(self):
        env = Cluster_Environment([None] * 2, [SimpleNamespace(bandwidth=20)] * 2)
        # AP rows, STA columns: include negative dB and a nonzero dB example.
        env._get_link_sinrs_db = Mock(return_value=np.array([[0., 10.], [-10., 0.]]))
        return env

    def test_db_conversion_mbps_and_no_load_division_after_association(self):
        env = self.fixture()
        env.connection_matrix = np.array([[1, 0], [1, 0]])
        np.testing.assert_allclose(env.get_theoretical_link_capacities(0),
                                   [20., 20. * np.log2(11.)])
        env.connection_matrix = np.eye(2, dtype=int)
        np.testing.assert_allclose(env.get_theoretical_link_capacities(0), [20., 20.])
        env.connection_matrix = np.array([[0, 1], [0, 0]])
        np.testing.assert_allclose(env.get_theoretical_link_capacities(0),
                                   [20. * np.log2(1.1), 0.])

    def test_idle_aps_and_unassociated_stas_give_zero_not_nan(self):
        env = self.fixture()
        with np.errstate(all='raise'):
            np.testing.assert_array_equal(env.get_theoretical_link_capacities(0), [0., 0.])

    def test_metric_is_independent_of_beta_demands_and_random_draws(self):
        np.random.seed(42)
        env, times = fixed_mobile_cluster(default_simulation_params(), 5, num_stas=2, num_aps=2)
        env.set_action(1, times[0])
        before = env._get_state(times[0])
        for sta in env.stas:
            sta.get_data_rate = Mock(side_effect=AssertionError('Metric must not draw demand'))
        rng = np.random.get_state()
        rates = env.get_theoretical_link_capacities(times[0])
        env.beta = 100.
        np.testing.assert_array_equal(env.get_theoretical_link_capacities(times[0]), rates)
        current_rng = np.random.get_state()
        self.assertEqual(rng[0], current_rng[0])
        np.testing.assert_array_equal(rng[1], current_rng[1])
        self.assertEqual(rng[2:], current_rng[2:])
        # The radio ratios used in the metric are exactly those in the state.
        np.testing.assert_array_equal(before[:4], env._get_link_sinrs_db(times[0]).flatten())
        self.assertTrue(np.isfinite(rates).all())

    def test_comparison_measures_only_one_action_at_the_training_endpoint(self):
        np.random.seed(4)
        torch.manual_seed(4)
        env, _ = fixed_mobile_cluster(default_simulation_params(), 5, num_stas=2, num_aps=2)
        times = np.array([0., .01, .02, .025, .04])
        observed = []

        def measure(current_env, t):
            self.assertEqual(t, .02)
            observed.append(current_env.connection_matrix.copy())
            return np.array([1., 3.])

        with patch.object(Cluster_Environment, 'get_theoretical_throughputs', measure):
            results = compare_architectures(env, times, 1, 2, include_max_rssi=True, progress=False)
        self.assertEqual(len(observed), 4)  # One measurement for each method, never at later times.
        for i, result in enumerate(results.values()):
            self.assertEqual(result['evaluation_time'], .02)
            np.testing.assert_array_equal(result['sta_throughputs_mbps'], [1., 3.])
            self.assertAlmostEqual(result['mean_throughput_mbps'], 2.)
            self.assertAlmostEqual(result['window_mean_throughput_mbps'], 2.)
            np.testing.assert_array_equal(observed[i], matrix_representation(result['evaluation_action'], 2, 2))
            if result['agent'] is not None:
                self.assertEqual(result['agent'].training_end_time, .02)
                self.assertEqual(len(result['agent'].replay_buffer), 2)
            self.assertNotIn('evaluation_durations', result)

        # No future continuation is required, and supplying one cannot change the snapshot.
        short = compare_architectures(env, times[:3], 1, 2, progress=False)
        long = compare_architectures(env, times, 1, 2, progress=False)
        for name in short:
            for key in ('evaluation_time', 'evaluation_action', 'sta_throughputs_mbps',
                        'mean_throughput_mbps', 'episode_rewards'):
                np.testing.assert_array_equal(short[name][key], long[name][key])


if __name__ == '__main__':
    unittest.main()

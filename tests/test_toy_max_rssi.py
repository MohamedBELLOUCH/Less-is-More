"""Max-RSSI must track motion and share the learned policies' evaluation inputs."""

import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

import toy_scenarios
from simulation_parameters import default_simulation_params
from toy_scenarios import compare_architectures, evaluate_max_rssi, fixed_mobile_cluster


class ToyMaxRSSITests(unittest.TestCase):
    def test_mobile_links_ties_and_source_scenario_are_preserved(self):
        np.random.seed(42)
        env, _ = fixed_mobile_cluster(default_simulation_params(), 4, num_stas=2, num_aps=2)
        for ap, position in zip(env.aps, [(0., 0.), (10., 0.)]):
            ap.position = np.array(position)
            ap.central_freq = 5.
        for sta in env.stas:
            sta._mobility = None
            sta.trajectory = {i: np.array([9., 0.]) for i in range(4)}
        env.stas[0].trajectory = {i: np.array([x, 0.]) for i, x in enumerate([1., 9., 5., 5.])}
        original = pickle.dumps(env)
        for t, action in [(0., 2), (.01, 3), (.02, 2)]:
            result = evaluate_max_rssi(env, t)
            self.assertEqual(result['evaluation_action'], action)
            self.assertEqual(result['evaluation_time'], t)
        self.assertEqual(pickle.dumps(env), original)
        self.assertIsNone(result['agent'])
        self.assertEqual(result['episode_rewards'].size, 0)
        self.assertEqual(result['parameter_count'], 0)
        self.assertEqual(result['training_seconds'], 0.)
        self.assertEqual(result['device'], 'cpu')
        self.assertEqual(result['sta_throughputs_mbps'].shape, (2,))
        self.assertTrue(np.isfinite(result['evaluation_reward']))
        self.assertAlmostEqual(result['mean_throughput_mbps'], result['sta_throughputs_mbps'].mean())
        for sta in result['environment'].stas:
            self.assertEqual(sta.association_history[-1][0], .02)

    def test_shared_demands_and_learned_results_survive_baseline_radio_draws(self):
        np.random.seed(17)
        params = default_simulation_params()
        params['sta_base_params']['data_rates'] = [10, 30, 50]
        params['ap_base_params']['shadowing_loss'] = 4.
        env, times = fixed_mobile_cluster(params, 10, num_stas=2, num_aps=2)
        observations = []
        original_evaluate = toy_scenarios._evaluate_policy

        def capture(environment, t, select_action, **kwargs):
            original_state = environment._get_state
            current_observations = []
            observations.append(current_observations)

            def state(t):
                value = original_state(t)
                current_observations.append(value[4:6].copy())
                return value

            with patch.object(environment, '_get_state', side_effect=state):
                return original_evaluate(environment, t, select_action, **kwargs)

        options = {name: {'batch_size': 2} for name in ('DQA', 'DQN', 'AQL')}
        reference = compare_architectures(env, times, 1, 4, agent_options=options, progress=False)
        with patch('toy_scenarios._evaluate_policy', side_effect=capture):
            results = compare_architectures(env, times, 1, 4, agent_options=options,
                                            include_max_rssi=True, progress=False)
        self.assertEqual(list(results), ['DQA', 'DQN', 'AQL', 'Max-RSSI'])
        self.assertEqual(len(observations), 4)
        self.assertEqual(len(observations[-1]), 2)  # One observation and reward at the same instant.
        for i, name in enumerate(results):
            np.testing.assert_array_equal(observations[i], observations[-1])
            self.assertEqual(results[name]['evaluation_time'], times[4])
        for name in reference:
            for key in ('episode_rewards', 'evaluation_reward', 'evaluation_action',
                        'sta_throughputs_mbps'):
                np.testing.assert_array_equal(results[name][key], reference[name][key])
            for key, value in results[name]['agent'].get_parameters().items():
                torch.testing.assert_close(value, reference[name]['agent'].get_parameters()[key])
        standalone = evaluate_max_rssi(env, times[4])
        for key in ('evaluation_action', 'evaluation_reward', 'sta_throughputs_mbps'):
            np.testing.assert_array_equal(standalone[key], results['Max-RSSI'][key])

    def test_invalid_evaluation_instants_are_rejected(self):
        env, times = fixed_mobile_cluster(default_simulation_params(), 3)
        for invalid in (-1, np.nan, np.inf, True, '0', [], [0., 0.], [[0., 1.]]):
            with self.subTest(time=invalid), self.assertRaises(ValueError):
                evaluate_max_rssi(env, invalid)
        with self.assertRaisesRegex(ValueError, 'include_max_rssi'):
            compare_architectures(env, times, 1, 2, include_max_rssi='yes', progress=False)


if __name__ == '__main__':
    unittest.main()

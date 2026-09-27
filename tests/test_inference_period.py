"""Physical-time continuation with frozen policies and per-decision measurements."""

import copy
import pickle
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from rl_common import QLearningAgent
from simulation_parameters import default_simulation_params
from toy_scenarios import _evaluate_policy, compare_architectures, fixed_mobile_cluster
from utils import matrix_representation


class InferencePeriodTests(unittest.TestCase):
    def test_off_grid_responses_change_actions_without_creating_extra_measurements(self):
        np.random.seed(42)
        env, _ = fixed_mobile_cluster(default_simulation_params(), 2, evaluation_duration=.08)
        samples = np.arange(8) * .01
        responses = np.arange(5) * env.response_time
        selected = Mock(side_effect=[0, 1, 2, 3, 4])
        result = _evaluate_policy(env, samples, selected, seed=9, device=torch.device('cpu'),
                                  end_time=.08, name='Test', progress=False,
                                  response_times=responses)
        self.assertEqual(selected.call_count, 5)
        np.testing.assert_array_equal(result['inference_decision_times'], responses)
        np.testing.assert_array_equal(result['evaluation_times'], samples)
        np.testing.assert_array_equal(result['evaluation_actions'], [0, 0, 1, 1, 2, 2, 3, 4])
        for sta in env.stas:
            np.testing.assert_array_equal([t for t, _ in sta.association_history], responses)

    def test_ten_seconds_preserve_training_prefix_and_separate_grid_and_jumps(self):
        params = default_simulation_params()
        np.random.seed(42)
        original_env, original_times = fixed_mobile_cluster(params, 300)
        np.random.seed(42)
        env, times = fixed_mobile_cluster(params, 300, evaluation_duration=10.)
        np.testing.assert_array_equal(times[:301], original_times)
        self.assertEqual(times[-1], times[300] + 10.)
        self.assertTrue(np.all(np.diff(times) > 0))
        np.testing.assert_allclose(times[300:-1], times[300] + np.arange(1000) * params['time_step'])
        new_jumps = 0
        for old, new in zip(original_env.stas, env.stas):
            for t, position in old.trajectory.items():
                np.testing.assert_array_equal(new.trajectory[t], position)
            for t in new.trajectory:
                self.assertLessEqual(t, times[-1])
                new_jumps += t > times[300]
        self.assertGreater(new_jumps, 0)

    def test_inference_has_no_training_side_effects_and_uses_the_shared_timeline(self):
        np.random.seed(21)
        params = default_simulation_params()
        params['sta_base_params']['data_rates'] = [10, 30, 50]
        duration = .055
        env, times = fixed_mobile_cluster(params, 4, num_stas=2, num_aps=2,
                                          evaluation_duration=duration)
        original_env = pickle.dumps(env)
        frozen = {}
        train = QLearningAgent.train

        def record(agent, *args, **kwargs):
            rewards = train(agent, *args, **kwargs)
            frozen[agent.architecture] = {
                'parameters': agent.get_parameters(),
                'target': copy.deepcopy(agent.target_net.state_dict()),
                'optimizer': copy.deepcopy(agent.optimizer.state_dict()),
                'replay': pickle.dumps(list(agent.replay_buffer.buffer)),
                'count': agent.step_count, 'epsilon': agent.epsilon,
            }
            agent.train_step = Mock(side_effect=AssertionError('Inference must not train'))
            agent.optimizer.step = Mock(side_effect=AssertionError('Inference must not optimize'))
            agent.replay_buffer.push = Mock(side_effect=AssertionError('Inference must not insert replay'))
            if hasattr(agent, 'proposal_optimizer'):
                frozen[agent.architecture]['proposal_optimizer'] = copy.deepcopy(agent.proposal_optimizer.state_dict())
                agent.proposal_optimizer.step = Mock(side_effect=AssertionError('Proposal must stay frozen'))
            return rewards

        options = {name: {'batch_size': 2} for name in ('DQA', 'DQN', 'AQL')}
        with patch.object(QLearningAgent, 'train', record):
            results = compare_architectures(env, times, 1, 4, evaluation_duration=duration,
                                            include_max_rssi=True, agent_options=options, progress=False)
        self.assertEqual(pickle.dumps(env), original_env)
        for name, result in results.items():
            np.testing.assert_array_equal(result['evaluation_times'], times[4:-1])
            self.assertEqual(result['evaluation_start_time'], times[4])
            self.assertEqual(result['evaluation_end_time'], times[4] + duration)
            self.assertLess(result['evaluation_time'], result['evaluation_end_time'])
            self.assertEqual(len(result['evaluation_actions']), len(times) - 5)
            self.assertEqual(result['evaluation_sta_throughputs_mbps'].shape, (len(times) - 5, 2))
            np.testing.assert_allclose(result['evaluation_mean_throughputs_mbps'],
                                       result['evaluation_sta_throughputs_mbps'].mean(axis=1))
            self.assertEqual(result['mean_throughput_mbps'], result['evaluation_mean_throughputs_mbps'][-1])
            self.assertEqual(result['window_mean_throughput_mbps'],
                             result['evaluation_mean_throughputs_mbps'].mean())
            np.testing.assert_array_equal(result['window_sta_throughputs_mbps'],
                                           result['evaluation_sta_throughputs_mbps'].mean(axis=0))
            np.testing.assert_array_equal(result['evaluation_required_rates_mbps'],
                                           results['Max-RSSI']['evaluation_required_rates_mbps'])
            expected_loads = np.array([
                matrix_representation(int(action), 2, 2).T @ rates
                for action, rates in zip(result['evaluation_actions'],
                                          result['evaluation_required_rates_mbps'])
            ])
            np.testing.assert_array_equal(result['evaluation_ap_demands_mbps'], expected_loads)
            expected_jain = expected_loads.sum(axis=1)**2 / (2 * (expected_loads**2).sum(axis=1))
            np.testing.assert_allclose(result['evaluation_jain_indices'], expected_jain)
            self.assertEqual(result['mean_jain_index'], expected_jain.mean())
            self.assertEqual(result['jain_index'], expected_jain[-1])
            if name == 'Max-RSSI':
                np.testing.assert_allclose(np.diff(result['inference_decision_times']), params['time_step'])
                continue
            np.testing.assert_allclose(np.diff(result['inference_decision_times']), env.response_time)
            self.assertLess(len(result['inference_decision_times']), len(result['evaluation_times']))
            for t, action in zip(result['evaluation_times'], result['evaluation_actions']):
                i = np.searchsorted(result['inference_decision_times'], t, side='right') - 1
                self.assertEqual(action, result['inference_actions'][i])
            agent = result['agent']
            self.assertFalse(agent.policy_net.training)
            self.assertEqual(agent.training_end_time, times[4])
            self.assertEqual(agent.step_count, frozen[name]['count'])
            self.assertEqual(agent.epsilon, frozen[name]['epsilon'])
            self.assertEqual(pickle.dumps(list(agent.replay_buffer.buffer)), frozen[name]['replay'])
            torch.testing.assert_close(agent.get_parameters(), frozen[name]['parameters'], rtol=0, atol=0)
            torch.testing.assert_close(agent.target_net.state_dict(), frozen[name]['target'], rtol=0, atol=0)
            torch.testing.assert_close(agent.optimizer.state_dict(), frozen[name]['optimizer'], rtol=0, atol=0)
            if name == 'AQL':
                torch.testing.assert_close(agent.proposal_optimizer.state_dict(),
                                           frozen[name]['proposal_optimizer'], rtol=0, atol=0)

    def test_invalid_duration_or_missing_continuation_fails_before_training(self):
        params = default_simulation_params()
        env, times = fixed_mobile_cluster(params, 4)
        for duration in (-1., np.nan, np.inf, True, '10'):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                fixed_mobile_cluster(params, 4, evaluation_duration=duration)
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                compare_architectures(env, times, 1, 4, evaluation_duration=duration, progress=False)
        with patch('toy_scenarios.make_q_network') as network, self.assertRaisesRegex(ValueError, 'cover'):
            compare_architectures(env, times, 1, 4, evaluation_duration=10., progress=False)
        network.assert_not_called()


if __name__ == '__main__':
    unittest.main()

"""Reward beta must control smoothing in both training and evaluation."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from cluster_environment import Cluster_Environment
from DQA_architecture import DQA, DQA_Agent
from simulation_parameters import default_simulation_params
from toy_scenarios import fixed_mobile_cluster
from utils import matrix_representation


class RewardSmoothingTests(unittest.TestCase):
    def fixture(self, rates=(10., 30., 50.), beta=.1):
        env = Cluster_Environment([None] * 3, [SimpleNamespace(bandwidth=40)] * 3, beta=beta)
        env.connection_matrix = np.eye(3)
        env._get_state = Mock(return_value=np.r_[np.full(9, 30.), rates, np.ones(3)])
        return env

    def test_zero_intermediate_and_large_beta_match_reward_limits(self):
        scale = 40 * np.log(31) / np.log(2)
        env = self.fixture()
        self.assertAlmostEqual(env._get_reward(0, beta=0), scale * (1/10 + 1/30 + 1/50))
        middle_rates = [30 - 20 * np.exp(-.8), 30, 30 + 20 * np.exp(-.8)]
        self.assertAlmostEqual(env._get_reward(0, beta=.001), scale * sum(1 / d for d in middle_rates))
        self.assertAlmostEqual(env._get_reward(0, beta=1), scale * 3/30)
        self.assertNotAlmostEqual(env._get_reward(0, beta=0), env._get_reward(0, beta=.1))

    def test_equal_rates_are_unaffected_by_beta(self):
        env = self.fixture(rates=(10., 10., 10.))
        expected = env._get_reward(0, beta=0)
        for beta in (.0001, .01, 1., 100.):
            self.assertEqual(env._get_reward(0, beta=beta), expected)

    def test_environment_default_overrides_and_old_pickle_fallback(self):
        env = self.fixture(beta=0)
        self.assertEqual(env._get_reward(0), env._get_reward(0, beta=0))
        self.assertNotEqual(env._get_reward(0), env._get_reward(0, beta=.1))
        self.assertEqual(env.beta, 0)  # A one-call override does not change the default.
        del env.beta
        self.assertEqual(env._get_reward(0), env._get_reward(0, beta=.1))

    def test_toy_beta_reaches_training_and_greedy_evaluation(self):
        np.random.seed(42)
        torch.manual_seed(42)
        env, times = fixed_mobile_cluster(default_simulation_params(), 4, beta=.001)
        # Fixed but heterogeneous rates isolate smoothing from per-call demand draws.
        for sta, rate in zip(env.stas, [10., 30., 50.]):
            sta.data_rates = [rate]
        initial = DQA(env.state_dim, 9).get_parameters()
        agent = DQA_Agent(env, initial, epsilon_start=0)
        agent.train(1, 4, decision_times=times, verbose=False)
        self.assertEqual(env.beta, .001)
        for state, action, reward, _, _ in agent.replay_buffer.buffer:
            association = matrix_representation(action, 3, 3)
            loads = association.sum(axis=0)
            sinrs = state[:9].reshape(3, 3).T
            demands = np.array([30 - 20 * np.exp(-.8), 30, 30 + 20 * np.exp(-.8)])
            expected = sum(40 * np.log(1 + sinrs[i, j]) / (demands[i] * np.log(loads[j] + 1))
                           for i, j in zip(*np.nonzero(association)))
            self.assertAlmostEqual(reward, expected)
        action = agent.select_action(env._get_state(times[-1]), exploration=False)
        reward = env.step(action, times[-1])
        self.assertAlmostEqual(reward, env._get_reward(times[-1], beta=.001))
        self.assertNotAlmostEqual(reward, env._get_reward(times[-1], beta=0))

    def test_invalid_beta_is_rejected(self):
        for beta in (-1, np.nan, np.inf, True, '0.1'):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                self.fixture(beta=beta)
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                self.fixture()._get_reward(0, beta=beta)


if __name__ == '__main__':
    unittest.main()

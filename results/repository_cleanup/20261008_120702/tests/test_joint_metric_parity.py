"""Exact parity with the RAPSOVA toy evaluator, without generation or training."""

import copy
import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from joint_simulation import evaluate_rapsova_sr
from network_evaluation import evaluate_network_policies, network_evaluation_window
from qdb import QDBMS
from rl_common import QLearningAgent
from spatial_reuse_dqn.agent import InstantDQNAgent
from spatial_reuse_dqn.config import DQNConfig
from spatial_reuse_dqn.network_controller import ChannelSRController
from test_joint_spatial_reuse import fixture


class JointMetricParityTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        np.random.seed(21)
        random.seed(21)
        torch.manual_seed(21)

    def saved_state(self, architecture='DQN', base_step=.01):
        scenario = fixture()  # Explicit, tiny node/event fixture; no generator calls.
        scenario['simulation_params']['time_step'] = base_step
        params = scenario['simulation_params']
        sequences = {ch: [0.] * 3 for ch in params['channel_freqs']}
        controller = ChannelSRController(
            scenario, sequences, {ch: 0. for ch in sequences}, history_length=3,
            agent_config=DQNConfig(architecture='DQA', hidden_sizes=(6,)), seed=3,
        )
        qdb = QDBMS(2, 2, architecture=architecture)
        # Synthetic saved cutoff/weights: no experiment or training is needed
        # to verify measurement definitions, inference clocks and frozen state.
        qdb.training_steps = sum(t <= .21 for t in scenario['decision_times_dict'])
        qdb.training_end_time = sorted(scenario['decision_times_dict'])[qdb.training_steps - 1]
        qdb.approximate_rewards = False
        stas, aps = copy.deepcopy((scenario['STAs'], scenario['APs']))
        for sta in stas:
            sta.assign_to_ap(aps[0], .21)
        return dict(scenario=scenario, qdb=qdb, STAs=stas, APs=aps,
                    sr_controller=controller, sr_global_models=controller.snapshot(),
                    training_steps=qdb.training_steps, training_end_time=qdb.training_end_time)

    def test_exact_metrics_windows_draws_actions_and_sampling_for_all_architectures(self):
        for architecture in ('DQN', 'DQA', 'AQL'):
            for base_step in (.01, .02):
                with self.subTest(architecture=architecture, base_step=base_step):
                    training = self.saved_state(architecture, base_step)
                    before = pickle.dumps(training)
                    with patch.object(InstantDQNAgent, 'observe', side_effect=AssertionError('No SR training')), \
                         patch.object(QLearningAgent, 'train_step', side_effect=AssertionError('No RAPSOVA training')):
                        reference = evaluate_network_policies(
                            training['scenario'], training['qdb'], initial_nodes=(training['STAs'], training['APs']),
                            duration=.2, seed=11, progress=False)
                        actual = evaluate_rapsova_sr(training, duration=.2, seed=11, progress=False)
                    self.assertEqual(pickle.dumps(training), before)
                    for method, label in [('RAPSOVA', 'RAPSOVA + federated SR'),
                                          ('Max-RSSI', 'Max-RSSI + fixed CCA')]:
                        left, right = actual[label], reference[method]
                        for key in ('evaluation_start_time', 'evaluation_end_time', 'measurement_time_step',
                                    'window_mean_throughput_mbps', 'mean_jain_index', 'fairness_valid_steps'):
                            self.assertEqual(left[key], right[key])
                        self.assertEqual(left['mean_throughput_mbps'], right['window_mean_throughput_mbps'])
                        for key in ('evaluation_times', 'inference_times', 'evaluation_mean_throughputs_mbps',
                                    'evaluation_jain_indices'):
                            np.testing.assert_array_equal(left[key], right[key])
                        self.assertEqual(len(left['history']), len(right['history']))
                        for lr, rr in zip(left['history'], right['history']):
                            for key in rr:
                                if isinstance(rr[key], np.ndarray):
                                    np.testing.assert_array_equal(lr[key], rr[key])
                                else:
                                    self.assertEqual(lr[key], rr[key])
                        self.assertTrue(left['sr_radio_history'])  # Frozen SR still runs alongside RAPSOVA.
                        for channel, agent in left['frozen_sr_agents'].items():
                            self.assertEqual(agent.update_count, 0)
                            self.assertEqual(agent.transition_count, 0)
                            torch.testing.assert_close(agent.online_network.state_dict(), training['sr_global_models'][channel])
                        self.assertFalse(np.isclose(left['mean_throughput_mbps'], left['mean_delivered_throughput_mbps']))

    def test_original_window_validation_rejects_missing_coverage(self):
        training = self.saved_state()
        with self.assertRaisesRegex(ValueError, 'entire evaluation window'):
            evaluate_rapsova_sr(training, duration=2., progress=False)
        start, _, _ = network_evaluation_window(training['scenario'], training['training_steps'], .2)
        self.assertGreater(start, training['training_end_time'])


if __name__ == '__main__':
    unittest.main()

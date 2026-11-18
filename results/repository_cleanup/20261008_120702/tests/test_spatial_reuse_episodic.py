"""EpL learns once per device sweep, with a common frozen comparison protocol."""

import copy
from dataclasses import replace
import math
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulation_parameters import default_simulation_params
from spatial_reuse_dqn import DQNConfig, EpisodicDQNAgent, InstantDQNAgent, Transition
from spatial_reuse_dqn.slot_environment import SpatialReuseEnvironment, generate_sr_scenario
from spatial_reuse_dqn.toy_experiment import (
    evaluate_sr_policies, train_episodic_learning, train_instant_learning,
)


def weights(agent, target=False):
    network = agent.target_network if target else agent.online_network
    return {key: value.detach().clone() for key, value in network.state_dict().items()}


class EpisodicLearningTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.config = DQNConfig(observation_dim=4, action_count=5, hidden_sizes=(8,),
                                batch_size=2, replay_capacity=32, target_update_interval=2,
                                epsilon_decay=.2, seed=7)

    def transition(self, value=.1):
        return Transition(np.full(4, value, dtype=np.float32), 1, .7,
                          np.full(4, value + .2, dtype=np.float32), False)

    def assert_weights(self, actual, expected):
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_episodic_storage_then_one_update_and_one_epsilon_decay(self):
        agent = EpisodicDQNAgent(self.config)
        initial = weights(agent)
        instant = InstantDQNAgent(self.config)
        self.assert_weights(weights(instant), initial)
        for _ in range(3):
            update = agent.observe(self.transition())
            self.assertIsNone(update.loss)
            self.assertEqual(agent.update_count, 0)
            self.assertEqual(agent.epsilon, 1.)
            self.assert_weights(weights(agent), initial)
            instant.observe(self.transition())
        self.assertEqual(agent.pending_transitions, 3)
        result = agent.end_episode()
        self.assertIsNotNone(result.loss)
        self.assertEqual(agent.update_count, 1)
        self.assertEqual(agent.episode_count, 1)
        self.assertEqual(agent.pending_transitions, 0)
        self.assertAlmostEqual(agent.epsilon, math.exp(-.2))
        self.assertFalse(result.target_synced)
        self.assert_weights(weights(agent, target=True), initial)
        self.assertTrue(any(not torch.equal(v, initial[k]) for k, v in weights(agent).items()))
        self.assertEqual(instant.update_count, 2)
        self.assertAlmostEqual(instant.epsilon, math.exp(-.6))
        for _ in range(2):
            agent.observe(self.transition(.4))
            self.assertAlmostEqual(agent.epsilon, math.exp(-.2))
            self.assertEqual(agent.update_count, 1)
        result = agent.end_episode()
        self.assertTrue(result.target_synced)
        self.assertEqual(agent.update_count, 2)
        self.assert_weights(weights(agent, target=True), weights(agent))
        empty = agent.end_episode()
        self.assertIsNone(empty.loss)
        self.assertEqual(agent.update_count, 2)
        self.assertEqual(agent.episode_count, 2)

    def test_replay_warmup_does_not_manufacture_optimizer_steps(self):
        agent = EpisodicDQNAgent(replace(self.config, batch_size=4))
        for episode in range(3):
            agent.observe(self.transition())
            result = agent.end_episode()
            self.assertIsNone(result.loss)
            self.assertEqual(agent.update_count, 0)
            self.assertAlmostEqual(agent.epsilon, math.exp(-.2 * (episode + 1)))
        agent.observe(self.transition())
        self.assertIsNotNone(agent.end_episode().loss)
        self.assertEqual(agent.update_count, 1)

    def test_checkpoint_resumes_mid_sweep_and_rejects_wrong_learning_pattern(self):
        agent = EpisodicDQNAgent(self.config)
        agent.observe(self.transition())
        agent.observe(self.transition(.3))
        agent.end_episode()
        agent.observe(self.transition(.5))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'episodic.pt'
            agent.save(path)
            restored = EpisodicDQNAgent.load(path)
            self.assertEqual(restored.episode_count, 1)
            self.assertEqual(restored.pending_transitions, 1)
            self.assertEqual(restored.transition_count, 3)
            self.assertEqual(restored.update_count, 1)
            self.assertEqual(restored.epsilon, agent.epsilon)
            self.assertEqual(restored.select_action(np.zeros(4)), agent.select_action(np.zeros(4)))
            self.assertEqual(restored.end_episode(), agent.end_episode())
            self.assert_weights(weights(restored), weights(agent))
            self.assert_weights(weights(restored, target=True), weights(agent, target=True))
            with self.assertRaisesRegex(ValueError, 'matching agent class'):
                InstantDQNAgent.load(path)
            instant = InstantDQNAgent(self.config)
            instant.observe(self.transition())
            instant.save(path)
            old = torch.load(path, weights_only=True)
            old.pop('learning_pattern')
            torch.save(old, path)
            loaded = InstantDQNAgent.load(path)
            self.assertEqual(loaded.transition_count, instant.transition_count)
            self.assertEqual(loaded.epsilon, instant.epsilon)
            self.assert_weights(weights(loaded), weights(instant))
            with self.assertRaisesRegex(ValueError, 'matching agent class'):
                EpisodicDQNAgent.load(path)

    def make_runs(self):
        scenario = generate_sr_scenario(default_simulation_params(), 80, seed=0, progress=False)
        options = dict(episodes=3, control_slots=1, history_length=4,
                       agent_config=self.config, seed=7, progress=False)
        return scenario, {
            'InstL': train_instant_learning(scenario, **options),
            'EpL': train_episodic_learning(scenario, **options),
        }

    def test_epilogue_updates_once_after_all_same_device_experiences(self):
        scenario = generate_sr_scenario(default_simulation_params(), 80, seed=0, progress=False)
        original = pickle.dumps(scenario)
        calls = {}
        observe = EpisodicDQNAgent.observe
        end = EpisodicDQNAgent.end_episode

        def track_observe(agent, transition):
            before, epsilon = weights(agent), agent.epsilon
            result = observe(agent, transition)
            self.assert_weights(weights(agent), before)
            self.assertEqual(agent.epsilon, epsilon)
            self.assertFalse(transition.terminated)
            calls.setdefault(id(agent), []).append('device')
            return result

        def track_end(agent):
            calls.setdefault(id(agent), []).append('end')
            return end(agent)

        with patch.object(EpisodicDQNAgent, 'observe', track_observe), \
             patch.object(EpisodicDQNAgent, 'end_episode', track_end):
            result = train_episodic_learning(scenario, episodes=3, control_slots=1,
                                             history_length=4, agent_config=self.config, progress=False)
        self.assertEqual(pickle.dumps(scenario), original)
        for ap, agent in enumerate(result['agents']):
            expected = []
            for count in result['episode_decisions'][:, ap]:
                expected += ['device'] * count + ['end']
            self.assertEqual(calls[id(agent)], expected)
            self.assertEqual(agent.episode_count, 3)
            self.assertEqual(agent.update_count, 3)
        np.testing.assert_array_equal(result['episode_updates'], 1)
        np.testing.assert_allclose(result['episode_epsilons'],
                                   np.repeat(np.exp(-.2 * np.arange(1, 4))[:, None], 3, axis=1))
        np.testing.assert_allclose(result['cumulative_rewards'], result['episode_rewards'].cumsum(axis=0))

    def test_three_way_evaluation_has_common_neutral_state_and_frozen_models(self):
        scenario, runs = self.make_runs()
        self.assertEqual(runs['InstL']['training_end_slot'], runs['EpL']['training_end_slot'])
        np.testing.assert_array_equal(runs['InstL']['episode_decisions'], runs['EpL']['episode_decisions'])
        self.assertTrue(all(i.update_count > e.update_count
                            for i, e in zip(runs['InstL']['agents'], runs['EpL']['agents'])))
        # Ensure the common state is not copied from either training backlog.
        runs['InstL']['environment'].queued_bits[:] = 123456.
        snapshots = {name: (pickle.dumps(result['environment']),
                           [(weights(a), a.transition_count, a.update_count,
                             pickle.dumps(a.replay.state_dict()), a.epsilon) for a in result['agents']])
                     for name, result in runs.items()}
        neutral = SpatialReuseEnvironment(scenario, history_length=4)
        neutral.advance(runs['InstL']['training_end_slot'])
        with (patch.object(InstantDQNAgent, 'observe', side_effect=AssertionError('Frozen')),
              patch.object(EpisodicDQNAgent, 'observe', side_effect=AssertionError('Frozen')),
              patch.object(EpisodicDQNAgent, 'end_episode', side_effect=AssertionError('Frozen'))):
            comparison = evaluate_sr_policies(runs, duration=.05, progress=False)
        self.assertEqual(list(comparison), ['InstL', 'EpL', 'Fixed CCA'])
        for name, result in comparison.items():
            np.testing.assert_array_equal(result['evaluation_times'], comparison['Fixed CCA']['evaluation_times'])
            np.testing.assert_array_equal(result['required_rates_mbps'], comparison['Fixed CCA']['required_rates_mbps'])
            np.testing.assert_array_equal(result['associations'], comparison['Fixed CCA']['associations'])
            np.testing.assert_array_equal(result['initial_queued_bits'], neutral.queued_bits)
            np.testing.assert_array_equal(result['initial_histories'], neutral.histories)
            self.assertEqual(result['initial_state_source'], 'fixed_cca_continuation')
            self.assertEqual(result['window_mean_throughput_mbps'], result['sta_throughputs_mbps'].mean())
            for ap, frozen in enumerate(result['agents']):
                before, count, updates, replay, epsilon = snapshots[name][1][ap]
                self.assert_weights(weights(frozen), before)
                self.assertEqual((frozen.transition_count, frozen.update_count), (count, updates))
                self.assertEqual(pickle.dumps(frozen.replay.state_dict()), replay)
                self.assertEqual(frozen.epsilon, epsilon)
                self.assertFalse(frozen.online_network.training)
                self.assertTrue(all(not p.requires_grad for p in frozen.online_network.parameters()))
        for name, result in runs.items():
            self.assertEqual(pickle.dumps(result['environment']), snapshots[name][0])
            for ap, agent in enumerate(result['agents']):
                self.assert_weights(weights(agent), snapshots[name][1][ap][0])
        single = evaluate_sr_policies(runs['EpL'], duration=.05, progress=False)
        self.assertEqual(list(single), ['EpL', 'Fixed CCA'])
        np.testing.assert_array_equal(single['EpL']['initial_queued_bits'], runs['EpL']['environment'].queued_bits)

    def test_comparison_rejects_different_timelines_and_protocols(self):
        scenario, runs = self.make_runs()
        for key, bad_value, message in [
            ('scenario', copy.copy(scenario), 'same scenario'),
            ('training_end_slot', runs['EpL']['training_end_slot'] - 1, 'cutoff'),
            ('control_slots', 2, 'matching'),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                evaluate_sr_policies({'InstL': runs['InstL'], 'EpL': dict(runs['EpL'], **{key: bad_value})},
                                     duration=.05, progress=False)


if __name__ == '__main__':
    unittest.main()

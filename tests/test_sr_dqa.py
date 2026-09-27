"""State-action scalar Q approximation, Bellman updates and SR integration."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from simulation_parameters import default_simulation_params
from spatial_reuse_dqn import DQNConfig, EpisodicDQNAgent, InstantDQNAgent, Transition
from spatial_reuse_dqn.dqa_network import StateActionQNetwork
from spatial_reuse_dqn.toy_environment import generate_sr_scenario
from spatial_reuse_dqn.toy_experiment import train_spatial_reuse


class AnalyticStateActionNetwork(nn.Module):
    """Known Q(s,a) exposes incorrect action pairing and terminal bootstrap."""

    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.seen_states = []

    def forward(self, states, actions):
        self.seen_states.append(states.detach().clone())
        return self.scale * (states[:, :1] + 2 * actions)


class SpatialReuseDQATests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.config = DQNConfig(
            observation_dim=2, action_count=3, hidden_sizes=(8, 6),
            architecture="DQA", action_values=(-82., -46., -10.),
            batch_size=2, replay_capacity=16, target_update_interval=2,
            discount_factor=.5, epsilon_decay=.2, seed=7,
        )

    @staticmethod
    def transition(offset=0.):
        return Transition(np.array([.1 + offset, .2], dtype=np.float32), 1, .7,
                          np.array([.3 + offset, .4], dtype=np.float32), False)

    @staticmethod
    def weights(agent):
        return {key: value.detach().clone()
                for key, value in agent.online_network.state_dict().items()}

    def assert_weights_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_network_is_scalar_and_batched_enumeration_matches_each_pair(self):
        agent = InstantDQNAgent(self.config)
        self.assertIsInstance(agent.online_network, StateActionQNetwork)
        self.assertIsInstance(agent.target_network, StateActionQNetwork)
        layers = [layer for layer in agent.online_network.modules()
                  if isinstance(layer, nn.Linear)]
        self.assertEqual(layers[0].in_features, self.config.observation_dim + 1)
        self.assertEqual(layers[-1].out_features, 1)
        states = torch.tensor([[.2, .6], [.7, .1]])
        calls = []
        hook = agent.online_network.register_forward_hook(lambda module, inputs, output: calls.append(inputs[0].shape))
        actual = agent._all_action_values(agent.online_network, states)
        hook.remove()
        self.assertEqual(calls, [torch.Size([6, 2])])
        self.assertEqual(tuple(actual.shape), (2, 3))
        expected = torch.stack([
            torch.cat([agent.online_network(state[None], action[None]).reshape(1)
                       for action in agent._action_features])
            for state in states
        ])
        torch.testing.assert_close(actual, expected)
        chosen = torch.tensor([2, 0])
        torch.testing.assert_close(agent._selected_action_values(states, chosen),
                                   expected[torch.arange(2), chosen])
        np.testing.assert_allclose(agent.q_values(states[0].numpy()),
                                   expected[0].detach().numpy(), rtol=1e-6, atol=1e-7)
        self.assertEqual(agent.select_action(states[0].numpy(), explore=False),
                         int(expected[0].argmax()))

    def test_action_features_preserve_physical_spacing_and_order(self):
        config = replace(self.config, action_values=(-48., -82., -79.))
        agent = InstantDQNAgent(config)
        torch.testing.assert_close(agent._action_features,
                                   torch.tensor([[34 / 72], [0.], [3 / 72]]))
        fallback = InstantDQNAgent(replace(self.config, action_values=None))
        torch.testing.assert_close(fallback._action_features, torch.tensor([[0.], [.5], [1.]]))
        single = InstantDQNAgent(replace(self.config, action_count=1, action_values=None))
        torch.testing.assert_close(single._action_features, torch.tensor([[0.]]))

    def test_bellman_target_maximizes_scalar_action_values_and_skips_terminal(self):
        agent = InstantDQNAgent(self.config)
        agent.online_network = AnalyticStateActionNetwork(1)
        agent.target_network = AnalyticStateActionNetwork(3)
        agent.target_network.requires_grad_(False)
        agent.optimizer = torch.optim.SGD(agent.online_network.parameters(), lr=0.)
        batch = [
            Transition(np.array([1., 0.], dtype=np.float32), 1, .25,
                       np.array([4., 0.], dtype=np.float32), False),
            Transition(np.array([2., 0.], dtype=np.float32), 0, 1.,
                       np.array([100., 0.], dtype=np.float32), True),
        ]
        # Q(s,a)=[2,2]; targets=[.25 + .5*3*(4+2), 1] = [9.25,1].
        self.assertAlmostEqual(agent._train_batch(batch), (7.25 ** 2 + 1) / 2)
        visited = torch.cat(agent.target_network.seen_states)
        self.assertTrue(torch.all(visited[:, 0] == 4))
        self.assertEqual(visited.shape[0], self.config.action_count)

    def test_both_learning_cadences_optimize_the_scalar_network(self):
        for agent_class in (InstantDQNAgent, EpisodicDQNAgent):
            with self.subTest(agent=agent_class.__name__):
                agent = agent_class(self.config)
                initial = self.weights(agent)
                agent.observe(self.transition())
                self.assertEqual(agent.update_count, 0)
                agent.observe(self.transition(.2))
                if isinstance(agent, EpisodicDQNAgent):
                    self.assertEqual(agent.update_count, 0)
                    self.assert_weights_equal(self.weights(agent), initial)
                    self.assertIsNotNone(agent.end_episode().loss)
                    self.assertEqual(agent.episode_count, 1)
                self.assertEqual(agent.update_count, 1)
                self.assertTrue(any(not torch.equal(value, initial[key])
                                    for key, value in self.weights(agent).items()))
                agent.observe(self.transition(.4))
                if isinstance(agent, EpisodicDQNAgent):
                    update = agent.end_episode()
                    self.assertTrue(update.target_synced)
                self.assertEqual(agent.update_count, 2)
                for key, value in agent.target_network.state_dict().items():
                    torch.testing.assert_close(value, self.weights(agent)[key], rtol=0, atol=0)

    def test_checkpoints_restore_dqa_encoding_and_resume_both_cadences(self):
        for agent_class in (InstantDQNAgent, EpisodicDQNAgent):
            with self.subTest(agent=agent_class.__name__), tempfile.TemporaryDirectory() as folder:
                agent = agent_class(replace(self.config, action_values=(-82., -73., -48.)))
                agent.observe(self.transition())
                agent.observe(self.transition(.2))
                if isinstance(agent, EpisodicDQNAgent):
                    agent.end_episode()
                    agent.observe(self.transition(.4))
                path = Path(folder) / "dqa.pt"
                agent.save(path)
                restored = agent_class.load(path)
                self.assertEqual(restored.config.architecture, "DQA")
                self.assertEqual(restored.config.action_values, (-82., -73., -48.))
                torch.testing.assert_close(restored._action_features, agent._action_features)
                np.testing.assert_array_equal(restored.q_values([.2, .3]), agent.q_values([.2, .3]))
                self.assertEqual(restored.select_action([.2, .3]), agent.select_action([.2, .3]))
                self.assertEqual(restored.observe(self.transition(.6)), agent.observe(self.transition(.6)))
                if isinstance(agent, EpisodicDQNAgent):
                    self.assertEqual(restored.end_episode(), agent.end_episode())
                self.assert_weights_equal(self.weights(restored), self.weights(agent))

    def test_legacy_dqn_checkpoint_does_not_require_new_configuration_fields(self):
        agent = InstantDQNAgent(replace(self.config, architecture="DQN", action_values=None))
        agent.observe(self.transition())
        agent.observe(self.transition(.2))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            agent.save(path)
            checkpoint = torch.load(path, weights_only=True)
            checkpoint["config"].pop("architecture")
            checkpoint["config"].pop("action_values")
            torch.save(checkpoint, path)
            restored = InstantDQNAgent.load(path)
        self.assertEqual(restored.config.architecture, "DQN")
        np.testing.assert_array_equal(restored.q_values([.2, .3]), agent.q_values([.2, .3]))
        self.assertEqual(restored.observe(self.transition(.4)), agent.observe(self.transition(.4)))
        self.assert_weights_equal(self.weights(restored), self.weights(agent))

    def test_training_adapter_passes_actual_cca_grid_for_both_learning_patterns(self):
        scenario = generate_sr_scenario(default_simulation_params(), 100, seed=0, progress=False)
        grid = (-82., -73., -48.)
        for pattern in ("InstL", "EpL"):
            with self.subTest(pattern=pattern):
                result = train_spatial_reuse(
                    scenario, learning_pattern=pattern, episodes=3, control_slots=1,
                    history_length=2, cca_thresholds_dbm=grid,
                    agent_config=self.config, seed=7, progress=False,
                )
                for agent in result["agents"]:
                    self.assertEqual(agent.config.action_values, grid)
                    self.assertIsInstance(agent.online_network, StateActionQNetwork)
                    self.assertGreater(agent.update_count, 0)
                self.assertTrue(np.isfinite(result["episode_rewards"]).all())


if __name__ == "__main__":
    unittest.main()

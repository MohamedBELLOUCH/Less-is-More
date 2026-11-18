"""FedAvg arithmetic, exact physical-slot scheduling and SR training isolation."""
import copy
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

from wlan_parameters import default_simulation_params
from spatial_reuse_dqn import DQNConfig, InstantDQNAgent, Transition
from spatial_reuse_dqn.federation import average_local_models, initialize_common_model


class SpatialReuseFederationTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.config = DQNConfig(architecture='DQA', observation_dim=4, action_count=3,
                                action_values=(-82., -55., -48.), hidden_sizes=(6,),
                                batch_size=1, replay_capacity=16, target_update_interval=2)

    def assert_models_equal(self, left, right):
        for key, tensor in left.state_dict().items():
            torch.testing.assert_close(tensor, right.state_dict()[key], rtol=0, atol=0)

    def test_equal_average_broadcasts_without_touching_local_learning_state(self):
        for architecture in ('DQN', 'DQA'):
            agents = [InstantDQNAgent(replace(self.config, architecture=architecture, seed=i)) for i in range(3)]
            saved = []
            for agent, value in zip(agents, (1., 3., 8.)):
                transition = Transition(np.zeros(4, dtype=np.float32), 1, .3,
                                        np.ones(4, dtype=np.float32), False)
                agent.observe(transition)
                agent.observe(transition)  # An unfinished local sweep must survive.
                with torch.no_grad():
                    for p in agent.online_network.parameters():
                        p.fill_(value)
                    for p in agent.target_network.parameters():
                        p.fill_(-10.)
                saved.append((copy.deepcopy(agent.optimizer.state_dict()),
                              pickle.dumps(agent.replay.state_dict()), agent._action_rng.getstate(),
                              agent.update_count, agent.transition_count, agent.epsilon))
            result = average_local_models(agents)
            self.assertEqual(result['participants'], 3)
            self.assertGreater(result['model_bytes'], 0)
            for agent, before in zip(agents, saved):
                for p in agent.online_network.parameters():
                    torch.testing.assert_close(p, torch.full_like(p, 4.), rtol=0, atol=0)
                self.assert_models_equal(agent.online_network, agent.target_network)
                torch.testing.assert_close(agent.optimizer.state_dict(), before[0], rtol=0, atol=0)
                self.assertEqual((pickle.dumps(agent.replay.state_dict()), agent._action_rng.getstate(),
                                  agent.update_count, agent.transition_count, agent.epsilon), before[1:])
            with torch.no_grad():
                next(agents[0].online_network.parameters()).add_(7.)
            torch.testing.assert_close(next(agents[1].online_network.parameters()),
                                       torch.full_like(next(agents[1].online_network.parameters()), 4.))

    def test_common_initialization_preserves_separate_rng_streams(self):
        agents = [InstantDQNAgent(replace(self.config, seed=i)) for i in range(3)]
        states = [a._action_rng.getstate() for a in agents]
        reference = copy.deepcopy(agents[0].online_network)
        initialize_common_model(agents)
        for i, agent in enumerate(agents):
            self.assert_models_equal(agent.online_network, reference)
            self.assert_models_equal(agent.target_network, reference)
            self.assertEqual(agent._action_rng.getstate(), states[i])
            self.assertEqual(agent.update_count, 0)
        self.assertNotEqual(states[0], states[1])

    def test_incompatible_or_nonfinite_models_fail_before_any_broadcast(self):
        first = InstantDQNAgent(self.config)
        unchanged = copy.deepcopy(first.online_network)
        for other in (
            InstantDQNAgent(replace(self.config, architecture='DQN')),
            InstantDQNAgent(replace(self.config, hidden_sizes=(7,))),
            InstantDQNAgent(replace(self.config, action_values=(-55., -82., -48.))),
        ):
            with self.assertRaises(ValueError):
                average_local_models([first, other])
            self.assert_models_equal(first.online_network, unchanged)
        other = InstantDQNAgent(self.config)
        with torch.no_grad():
            next(other.online_network.parameters()).fill_(float('nan'))
        with self.assertRaises(ValueError):
            average_local_models([first, other])
        self.assert_models_equal(first.online_network, unchanged)
        with self.assertRaises(ValueError):
            average_local_models([])







if __name__ == '__main__':
    unittest.main()

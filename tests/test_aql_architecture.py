"""AQL sampled search, autoregressive learning, and collaboration regressions."""

import pickle
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from AQL_architecture import AQL, AQL_Agent, AQL_Subcontroller
from architectures import make_q_network
from qdb import QDBMS
from simulation import simulate_collaboration
from test_simulations import make_scenario, XI
from utils import matrix_representation


class AQLTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(22)
        random.seed(22)
        torch.manual_seed(22)

    def make_agent(self, n=2, m=2, epsilon=0., **kwargs):
        env = SimpleNamespace(num_stas=n, num_aps=m)
        network = make_q_network(n, m, 'AQL')
        return AQL_Agent(env, network.get_parameters(), epsilon, **kwargs)

    @staticmethod
    def set_additive_critic(network, first_weight, second_weight):
        """Make Q(a) = weight0 * STA0_AP1 + weight1 * STA1_AP1."""
        with torch.no_grad():
            for parameter in network.critic.parameters():
                parameter.zero_()
            network.critic[0].weight[0, 9] = first_weight
            network.critic[0].weight[0, 11] = second_weight
            network.critic[2].weight[0, 0] = 1
            network.critic[4].weight[0, 0] = 1

    def test_scalar_critic_and_action_encoding_match_environment(self):
        for n, m in [(1, 1), (2, 2), (3, 3)]:
            with self.subTest(n=n, m=m):
                state_dim = n*m+n+m
                network = AQL(state_dim, n, m)
                actions = torch.arange(m**n)
                encodings = network.action_representation(actions)
                expected = np.stack([matrix_representation(a, n, m).flatten()
                                     for a in range(m**n)])
                np.testing.assert_array_equal(encodings.numpy(), expected)
                digits = network.decode_actions(actions)
                torch.testing.assert_close(network.encode_actions(digits), actions)
                self.assertEqual(digits.shape, (m**n, n))
                self.assertEqual(network(torch.zeros(m**n, state_dim), encodings).shape, (m**n, 1))
                self.assertEqual(sum(isinstance(layer, nn.ReLU) for layer in network.critic), 2)
                self.assertEqual(network.critic[0].in_features, state_dim+n*m)
                self.assertEqual(network.critic[0].out_features, 64)
                self.assertEqual(network.critic[2].out_features, 64)
                self.assertEqual(network.critic[-1].out_features, 1)
        network = AQL(15, 3, 3)
        torch.testing.assert_close(network.decode_actions(torch.tensor([5, 19])),
                                   torch.tensor([[2, 1, 0], [1, 0, 2]]))

    def test_candidate_counts_round_up_and_preserve_uniform_proposal_order(self):
        for n, m, expected_count in [(1, 1, 1), (2, 2, 1), (2, 3, 2), (3, 3, 5), (5, 3, 41)]:
            with self.subTest(n=n, m=m):
                agent = self.make_agent(n, m)
                self.assertEqual(agent.num_uniform_samples, expected_count)
                self.assertEqual(agent.num_proposal_samples, expected_count)
                states = torch.zeros(2, n*m+n+m)
                uniform = torch.zeros(2, expected_count, dtype=torch.long)
                proposal = torch.full((2, expected_count), m**n-1, dtype=torch.long)
                with patch('AQL_architecture.torch.randint', return_value=uniform), \
                     patch.object(agent.policy_net.proposal, 'sample', return_value=proposal) as sampler:
                    candidates = agent.sample_candidates(states)
                sampler.assert_called_once_with(states, expected_count)
                torch.testing.assert_close(candidates, torch.cat([uniform, proposal], dim=1))
        custom = self.make_agent(num_uniform_samples=2, num_proposal_samples=7)
        self.assertEqual(custom.sample_candidates(torch.zeros(3, 8)).shape, (3, 9))
        for name in ['num_uniform_samples', 'num_proposal_samples']:
            for invalid in [0, -1, 1.5, True]:
                with self.subTest(name=name, invalid=invalid), self.assertRaises(ValueError):
                    self.make_agent(**{name: invalid})

    def test_proposal_is_normalized_autoregressive_and_samples_valid_actions(self):
        network = AQL(15, 3, 3)
        actions = torch.arange(27)
        states = torch.zeros(27, 15)
        logits = network.proposal.logits(states, actions)
        self.assertEqual(logits.shape, (27, 3, 3))
        digits = network.decode_actions(actions)
        expected_log_prob = logits.log_softmax(-1).gather(-1, digits[..., None]).squeeze(-1).sum(-1)
        torch.testing.assert_close(network.proposal.log_prob(states, actions), expected_log_prob)
        torch.testing.assert_close(expected_log_prob.exp().sum(), torch.tensor(1.))
        # Future/current digits cannot change a conditional; earlier digits can.
        torch.testing.assert_close(logits[0, 0], logits[26, 0])
        torch.testing.assert_close(logits[0, 1], logits[3, 1])
        torch.testing.assert_close(logits[0, 2], logits[9, 2])
        self.assertFalse(torch.allclose(logits[0, 1], logits[1, 1]))
        sampled = network.proposal.sample(torch.randn(4, 15), 20)
        self.assertEqual(sampled.shape, (4, 20))
        self.assertEqual(sampled.dtype, torch.long)
        self.assertTrue(((sampled >= 0) & (sampled < 27)).all())

    def test_sampled_argmax_batches_only_candidates_and_uses_online_critic(self):
        agent = self.make_agent(3, 3, num_uniform_samples=2, num_proposal_samples=2)
        states = torch.zeros(2, 15)
        candidates = torch.tensor([[0, 4, 1, 2], [5, 0, 4, 1]])

        def indexed_values(batch, encodings):
            self.assertEqual(batch.shape, (8, 15))
            digits = encodings.reshape(-1, 3, 3).argmax(-1)
            return (digits * torch.tensor([1, 3, 9])).sum(-1).float()[:, None]

        with patch.object(agent, 'sample_candidates', return_value=candidates), \
             patch.object(agent.policy_net, 'forward', side_effect=indexed_values) as critic, \
             patch.object(agent.target_net, 'forward', side_effect=AssertionError('Search used target critic')):
            best, uniform = agent._search(states)
        critic.assert_called_once()
        torch.testing.assert_close(best, torch.tensor([4, 5]))
        torch.testing.assert_close(uniform, torch.tensor([0, 5]))

    def test_exploration_preserves_maximizers_in_delayed_replay(self):
        agent = self.make_agent(epsilon=1.)
        # Distinct observations with equal values can have different sampled maxima.
        state, next_state = np.zeros(8), np.zeros(8)
        searches = [(torch.tensor([2]), torch.tensor([0])),
                    (torch.tensor([3]), torch.tensor([1]))]
        with patch.object(agent, '_search', side_effect=searches) as search:
            action = agent.select_action(state)
            self.assertEqual(action, 0)
            # Subcontrollers select at the next instant before pushing the old transition.
            self.assertEqual(agent.select_action(next_state, exploration=False), 3)
            agent.replay_buffer.push(state, action, 1., next_state, False)
            search.assert_called()
            self.assertEqual(search.call_count, 2)
        sample = agent.replay_buffer.sample(1)
        self.assertEqual(len(sample), 7)
        self.assertEqual(sample[1].item(), 0)
        self.assertEqual(sample[5].item(), 2)
        self.assertEqual(sample[6].item(), 3)
        self.assertEqual(sample[0].dtype, torch.float32)
        self.assertEqual(sample[1].dtype, torch.long)

    def test_replay_collects_missing_next_maximizer_and_skips_terminal_search(self):
        agent = self.make_agent(epsilon=1.)
        state, next_state, terminal = np.zeros(8), np.ones(8), np.full(8, 2.)
        searches = [(torch.tensor([2]), torch.tensor([0])),
                    (torch.tensor([3]), torch.tensor([1]))]
        with patch.object(agent, '_search', side_effect=searches) as search:
            action = agent.select_action(state)
            agent.replay_buffer.push(state, action, 1., next_state, False)
            agent.replay_buffer.push(next_state, 1, 2., terminal, True)
            self.assertEqual(search.call_count, 2)
        self.assertEqual(agent.replay_buffer.buffer[0][5:], (2, 3))
        self.assertEqual(agent.replay_buffer.buffer[1][5:], (3, 0))

    def test_bellman_target_uses_stored_next_maximizer_terminal_mask_and_sync(self):
        agent = self.make_agent(epsilon=.8, gamma=.5, batch_size=2,
                                epsilon_decay=.5, target_update_freq=2)
        self.set_additive_critic(agent.policy_net, 2., 4.)
        self.set_additive_critic(agent.target_net, 10., 20.)
        for _ in range(2):
            agent.replay_buffer.push(np.zeros(8), 0, 0., np.ones(8), False)
        sample = (torch.zeros(2, 8), torch.tensor([2, 0]), torch.tensor([1., 3.]),
                  torch.ones(2, 8), torch.tensor([0., 1.]), torch.tensor([3, 2]), torch.tensor([1, 3]))
        criterion = Mock(wraps=nn.MSELoss())
        target_before = agent.target_net.get_parameters()
        with patch.object(agent.replay_buffer, 'sample', return_value=sample), \
             patch.object(agent, '_search', side_effect=AssertionError('Replay resampled maximizers')), \
             patch('AQL_architecture.nn.MSELoss', return_value=criterion):
            agent.train_step()
        predicted, target = criterion.call_args.args
        torch.testing.assert_close(predicted.detach(), torch.tensor([4., 0.]))
        # Stored action 1 has Q=10; exhaustive target max would incorrectly use Q=30.
        torch.testing.assert_close(target, torch.tensor([6., 3.]))
        self.assertEqual(agent.step_count, 1)
        self.assertAlmostEqual(agent.epsilon, .4)
        for key, value in target_before.items():
            torch.testing.assert_close(value, agent.target_net.state_dict()[key])
        with patch.object(agent.replay_buffer, 'sample', return_value=sample), \
             patch.object(agent, '_search', side_effect=AssertionError('Replay resampled maximizers')):
            agent.train_step()
        self.assertEqual(agent.step_count, 2)
        for key, value in agent.policy_net.state_dict().items():
            torch.testing.assert_close(value, agent.target_net.state_dict()[key])

    def test_proposal_learns_stored_maximizer_instead_of_exploratory_action(self):
        agent = self.make_agent(batch_size=2, entropy_coefficient=0.)
        with torch.no_grad():
            for parameter in agent.policy_net.parameters():
                parameter.zero_()
        for _ in range(2):
            agent.replay_buffer.push(np.zeros(8), 0, 1., np.zeros(8), True)
        states = torch.zeros(2, 8)
        exploratory, maximizer = torch.zeros(2, dtype=torch.long), torch.full((2,), 3, dtype=torch.long)
        sample = (states, exploratory, torch.ones(2), states, torch.ones(2), maximizer, exploratory)
        before = agent.policy_net.proposal.log_prob(states, maximizer).detach()
        critic_before = {key: value.clone() for key, value in agent.policy_net.critic.state_dict().items()}
        with patch.object(agent.replay_buffer, 'sample', return_value=sample), \
             patch.object(agent, '_search', side_effect=AssertionError('Replay resampled maximizers')):
            agent.train_step()
        after = agent.policy_net.proposal.log_prob(states, maximizer).detach()
        self.assertTrue((after > before).all())
        self.assertTrue((agent.policy_net.proposal.log_prob(states, exploratory).detach() < before).all())
        self.assertTrue(any(not torch.equal(value, agent.policy_net.critic.state_dict()[key])
                            for key, value in critic_before.items()))

    def test_entropy_gradient_matches_exact_joint_entropy(self):
        agent = self.make_agent(entropy_coefficient=.3, entropy_samples=10)
        proposal = agent.policy_net.proposal
        with torch.no_grad():
            for parameter in proposal.parameters():
                parameter.zero_()
            # P(00)=P(11)=.4 and P(01)=P(10)=.1. Both prefixes matter.
            proposal.heads[1].weight[0, -2] = np.log(4.)
            proposal.heads[1].weight[1, -1] = np.log(4.)
        all_log_prob = proposal.log_prob(torch.zeros(4, 8), torch.arange(4))
        probability = all_log_prob.exp()
        torch.testing.assert_close(probability, torch.tensor([.4, .1, .1, .4]))
        exact_entropy = -(probability * all_log_prob).sum()
        exact_loss = -all_log_prob[0] - .3 * exact_entropy
        parameters = tuple(proposal.parameters())
        expected_gradients = torch.autograd.grad(exact_loss, parameters)
        # These rational-frequency samples give the exact expectation of the
        # score-function estimator, so the assertion needs no statistical tolerance.
        samples = torch.tensor([[0, 0, 0, 0, 1, 2, 3, 3, 3, 3]])
        with patch.object(proposal, 'sample', return_value=samples):
            loss, nll, entropy = agent._proposal_loss(torch.zeros(1, 8), torch.tensor([0]))
        actual_gradients = torch.autograd.grad(loss, parameters)
        torch.testing.assert_close(nll, -all_log_prob[0].detach())
        torch.testing.assert_close(entropy, exact_entropy.detach())
        for actual, expected in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_critic_and_proposal_both_round_trip_through_model_database(self):
        database = QDBMS(2, 2, 'AQL')
        update = database.request_model((2, 2))
        network = make_q_network(2, 2, 'AQL').update_parameters(update[0][0])
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.add_(.25)
        updated_parameters = network.get_parameters()
        update[0] = (updated_parameters, .3)
        update[2] = 10.
        database.upload_strategy_2((2, 2), update)
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.add_(10)
        received = database.request_model((2, 2))
        received_agent = AQL_Agent(SimpleNamespace(num_stas=2, num_aps=2), *received[0])
        for prefix in ['critic.', 'proposal.']:
            keys = [key for key in updated_parameters if key.startswith(prefix)]
            self.assertTrue(keys)
            for key in keys:
                torch.testing.assert_close(received_agent.get_parameters()[key], updated_parameters[key])
                torch.testing.assert_close(received_agent.target_net.state_dict()[key], updated_parameters[key])
        first_key = next(iter(received[0][0]))
        received[0][0][first_key].add_(100)
        torch.testing.assert_close(database.request_model((2, 2))[0][0][first_key],
                                   updated_parameters[first_key])

    def test_subcontroller_upload_and_download_preserve_both_networks_without_aliasing(self):
        scenario = make_scenario()
        stas = {sta.sta_id: sta for sta in scenario['STAs']}
        aps = {ap.ap_id: ap for ap in scenario['APs']}
        database = QDBMS(2, 2, 'AQL')
        source = AQL_Subcontroller((0, 0, 0), 0, 3, [0, 1], [0, 1], 4, episode_length=2)
        source.initialize(database.request_model((2, 2)), stas, aps)
        with torch.no_grad():
            for parameter in source.agent.policy_net.critic.parameters():
                parameter.add_(.25)
            for parameter in source.agent.policy_net.proposal.parameters():
                parameter.add_(.5)
        expected = source.agent.get_parameters()
        source.rewards_history = [1., 2.]
        source.cumulative_rewards_history = [3.]
        upload = source.get_local_update()
        for prefix in ['critic.', 'proposal.']:
            keys = [key for key in expected if key.startswith(prefix)]
            self.assertTrue(keys)
            for key in keys:
                torch.testing.assert_close(upload[0][0][key], expected[key])
        database.upload_strategy_2((2, 2), upload)
        download = database.request_model((2, 2))
        recipient = AQL_Subcontroller((0, 0, 1), 4, 7, [0, 1], [0, 1], 4, episode_length=2)
        recipient.initialize(download, stas, aps)
        with torch.no_grad():
            for parameter in source.agent.policy_net.parameters():
                parameter.add_(100)
            for value in upload[0][0].values():
                value.add_(200)
            for value in download[0][0].values():
                value.add_(300)
        retained = database.request_model((2, 2))[0][0]
        for key, value in expected.items():
            torch.testing.assert_close(recipient.agent.policy_net.state_dict()[key], value)
            torch.testing.assert_close(recipient.agent.target_net.state_dict()[key], value)
            torch.testing.assert_close(retained[key], value)

    def test_true_collaboration_trains_aql_and_preserves_scenario(self):
        scenario = make_scenario(interactions=60, episode_length=10)
        original = pickle.dumps(scenario)
        with patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
            result = simulate_collaboration(scenario, architecture='AQL', raw=True)
        self.assertEqual(result[0], 3)
        for controller in result[5].values():
            self.assertIsInstance(controller, AQL_Subcontroller)
            self.assertIsInstance(controller.agent, AQL_Agent)
            self.assertGreater(controller.agent.step_count, 0)
            self.assertEqual(len(controller.rewards_history), 60)
            self.assertTrue(np.isfinite(controller.rewards_history).all())
            self.assertTrue(all(len(row) == 7 for row in controller.agent.replay_buffer.buffer))
        self.assertEqual(pickle.dumps(scenario), original)

    def test_approximate_collaboration_carries_both_models_without_training(self):
        scenario = make_scenario()
        scenario['simulation_params']['architecture'] = 'AQL'
        with patch('rl_common.Simulator1D') as simulator, \
             patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
            simulator.return_value.sim_path.return_value = np.array([8., 10., 12.])
            result = simulate_collaboration(scenario, approximate=True, Xi=XI,
                                           threshold_sequences={(2, 2): [0, 0]})
        # Both simultaneous initial updates pass; the later equal-quality one fails > 0.
        self.assertEqual(result[0], 2)
        for controller in result[5].values():
            self.assertIsInstance(controller.agent.policy_net, AQL)
            self.assertEqual(controller.agent.step_count, 0)
            keys = controller.agent.get_parameters()
            self.assertTrue(any(key.startswith('critic.') for key in keys))
            self.assertTrue(any(key.startswith('proposal.') for key in keys))


if __name__ == '__main__':
    unittest.main()

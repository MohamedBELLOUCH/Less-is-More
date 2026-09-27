"""CUDA graph correctness: real updates, fresh randomness, and serialization."""

import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from AQL_architecture import AQL, AQL_Agent


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is not available')
class AQLGraphTests(unittest.TestCase):
    def make_agent(self, **kwargs):
        return AQL_Agent(SimpleNamespace(num_stas=2, num_aps=2),
                         AQL(8, 2, 2).get_parameters(), .5, device='cuda',
                         batch_size=2, **kwargs)

    def test_graph_updates_match_eager_and_do_not_add_hidden_training_steps(self):
        torch.manual_seed(123)
        eager = self.make_agent(cuda_graphs=False, entropy_coefficient=0., target_update_freq=3)
        graph = self.make_agent(cuda_graphs=True, entropy_coefficient=0., target_update_freq=3)
        graph.policy_net.update_parameters(eager.get_parameters())
        graph.target_net.update_parameters(eager.target_net.get_parameters())
        for agent in (eager, graph):
            agent.replay_buffer.buffer.extend([None, None])
        states = torch.linspace(-1., 1., 16, device='cuda').reshape(2, 8)
        for step in range(6):
            sample = (states + step / 10, torch.tensor([0, 3], device='cuda'),
                      torch.tensor([1. + step, -1.], device='cuda'), states.flip(0),
                      torch.tensor([0., 1.], device='cuda'),
                      torch.tensor([2, 1], device='cuda'), torch.tensor([3, 0], device='cuda'))
            # Toggling eager mode must invalidate cached gradient buffers.
            graph.cuda_graphs = step != 2
            for agent in (eager, graph):
                with patch.object(agent, '_sample_replay', return_value=sample):
                    agent.train_step()
                self.assertEqual(agent.step_count, step + 1)
                for optimizer in (agent.optimizer, agent.proposal_optimizer):
                    for state in optimizer.state.values():
                        self.assertEqual(int(state['step']), step + 1)
            self.assertEqual(eager.epsilon, graph.epsilon)
            for attr in ('policy_net', 'target_net'):
                for key, value in getattr(eager, attr).get_parameters().items():
                    torch.testing.assert_close(value, getattr(graph, attr).get_parameters()[key],
                                               rtol=1e-5, atol=1e-6)
            for key in eager.last_losses:
                self.assertAlmostEqual(eager.last_losses[key], graph.last_losses[key], places=5)

    def test_graph_draws_fresh_candidates_and_preserves_live_weights(self):
        agent = self.make_agent(num_proposal_samples=3, num_uniform_samples=4)
        state = torch.zeros(1, 8, device='cuda')
        before = agent.get_parameters()
        draws = [agent._search(state)[1].item() for _ in range(40)]
        self.assertGreater(len(set(draws)), 1)
        self.assertTrue(all(0 <= value < 4 for value in draws))
        for key, value in before.items():
            torch.testing.assert_close(value, agent.get_parameters()[key], rtol=0, atol=0)
        # Changing N or M must not silently retain the old captured sample budget.
        original_call = agent._cuda_search_call
        agent.num_uniform_samples = 5
        agent._search(state)
        self.assertIsNot(agent._cuda_search_call, original_call)
        self.assertEqual(agent._cuda_search_call.signature[-2:], (3, 5))
        # The cached search graph must read current critic parameters.
        with torch.no_grad():
            for parameter in agent.policy_net.critic.parameters():
                parameter.zero_()
        # All values tie: the first uniform draw must now win, in the cached graph.
        for _ in range(4):
            best, uniform = agent._search(state)
            torch.testing.assert_close(best, uniform)

    def test_graph_resources_are_rebuilt_after_agent_pickle(self):
        agent = self.make_agent()
        for i in range(3):
            state = np.full(8, .1 * i, dtype=np.float32)
            action = agent.select_action(state)
            agent.replay_buffer.push(state, action, 1., state + .1, False)
            agent.train_step()
        self.assertIsNotNone(agent._cuda_search_call)
        self.assertIsNotNone(agent._cuda_training_call)
        expected = agent.get_parameters()
        restored = pickle.loads(pickle.dumps(agent))
        self.assertIsNone(restored._cuda_search_call)
        self.assertIsNone(restored._cuda_training_call)
        for key, value in expected.items():
            torch.testing.assert_close(value, restored.get_parameters()[key])
        restored.select_action(np.zeros(8, dtype=np.float32))
        restored.train_step()
        self.assertIsNotNone(restored._cuda_search_call)
        self.assertIsNotNone(restored._cuda_training_call)
        self.assertEqual(restored.step_count, agent.step_count + 1)
        self.assertTrue(np.isfinite(list(restored.last_losses.values())).all())


if __name__ == '__main__':
    unittest.main()

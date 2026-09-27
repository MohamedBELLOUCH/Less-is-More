"""CPU/CUDA execution, portable model copies, and device-selection checks."""

import io
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from architectures import architecture_classes, make_q_network
from rl_common import resolve_device
from simulation_parameters import default_simulation_params
from toy_scenarios import compare_architectures, fixed_mobile_cluster


class DeviceTests(unittest.TestCase):
    def setUp(self):
        random.seed(22)
        np.random.seed(22)
        torch.manual_seed(22)

    def test_resolution_and_unavailable_cuda_fail_before_allocation(self):
        with patch('rl_common.torch.cuda.is_available', return_value=False):
            self.assertEqual(resolve_device(), torch.device('cpu'))
            self.assertEqual(resolve_device('auto'), torch.device('cpu'))
            self.assertEqual(resolve_device(torch.device('cpu')), torch.device('cpu'))
            for value in ('cuda', 'cuda:0', torch.device('cuda:0')):
                with self.subTest(device=value), self.assertRaisesRegex(RuntimeError, 'CUDA'):
                    resolve_device(value)
        with patch('rl_common.torch.cuda.is_available', return_value=True), \
             patch('rl_common.torch.cuda.device_count', return_value=2), \
             patch('rl_common.torch.cuda.current_device', return_value=0):
            self.assertEqual(resolve_device('auto').type, 'cuda')
            self.assertEqual(resolve_device('cuda').type, 'cuda')
            self.assertEqual(resolve_device('cuda:1'), torch.device('cuda:1'))
            with self.assertRaises((ValueError, RuntimeError)):
                resolve_device('cuda:2')
        for value in ('', 'invalid', 'mps', None, 0):
            with self.subTest(device=value), self.assertRaises((ValueError, TypeError)):
                resolve_device(value)

    def test_agents_keep_cpu_default_and_do_not_alias_initial_parameters(self):
        env = SimpleNamespace(num_stas=2, num_aps=2)
        for name in ('DQA', 'DQN', 'AQL'):
            with self.subTest(architecture=name):
                initial = make_q_network(2, 2, name).get_parameters()
                _, agent_class, _ = architecture_classes(name)
                agent = agent_class(env, initial, epsilon_start=0.)
                self.assertEqual(agent.device, torch.device('cpu'))
                for network in (agent.policy_net, agent.target_net):
                    for key, value in network.state_dict().items():
                        torch.testing.assert_close(value, initial[key])
                        self.assertNotEqual(value.data_ptr(), initial[key].data_ptr())
                action = agent.select_action(np.zeros(8, dtype=np.float32), exploration=False)
                self.assertIsInstance(action, int)
                self.assertIn(action, range(4))

    def _assert_optimizer_device(self, optimizer, device):
        self.assertTrue(optimizer.state)
        for parameter, state in optimizer.state.items():
            self.assertEqual(parameter.device, device)
            # Adam's noncapturable step counter can intentionally remain on CPU.
            for name in ('exp_avg', 'exp_avg_sq'):
                self.assertEqual(state[name].device, device)
                self.assertTrue(torch.isfinite(state[name]).all().item())

    def _assert_portable_copy_and_inference(self, agent):
        parameters = agent.get_parameters()
        snapshot = {key: value.clone() for key, value in parameters.items()}
        self.assertTrue(parameters)
        for key, value in parameters.items():
            self.assertEqual(value.device.type, 'cpu')
            self.assertFalse(value.requires_grad)
            self.assertTrue(torch.isfinite(value).all().item())
            if agent.device.type == 'cpu':
                self.assertNotEqual(value.data_ptr(), agent.policy_net.state_dict()[key].data_ptr())
        if agent.architecture == 'AQL':
            self.assertTrue(any(key.startswith('critic.') for key in parameters))
            self.assertTrue(any(key.startswith('proposal.') for key in parameters))

        # Load the actual exported checkpoint on CPU, without a map_location fixup.
        checkpoint = io.BytesIO()
        torch.save(parameters, checkpoint)
        checkpoint.seek(0)
        restored = torch.load(checkpoint, weights_only=True)
        _, agent_class, _ = architecture_classes(agent.architecture)
        cpu_agent = agent_class(agent.env, restored, epsilon_start=0., device='cpu')
        states = torch.linspace(-1., 1., steps=3 * agent.state_dim).reshape(3, agent.state_dim)
        actions = torch.tensor([0, 1, agent.action_space_size - 1])
        with torch.no_grad():
            source_values = agent._selected_action_values(states.to(agent.device), actions.to(agent.device))
            clone_values = cpu_agent._selected_action_values(states, actions)
            torch.testing.assert_close(source_values.cpu(), clone_values, rtol=1e-4, atol=1e-5)
            if agent.architecture == 'AQL':
                source_logits = agent.policy_net.proposal.logits(states.to(agent.device), actions.to(agent.device))
                clone_logits = cpu_agent.policy_net.proposal.logits(states, actions)
                torch.testing.assert_close(source_logits.cpu(), clone_logits, rtol=1e-4, atol=1e-5)

            # Neither later model updates nor edits to a received copy mutate an export.
            for parameter in agent.policy_net.parameters():
                parameter.add_(1.)
            for key, value in snapshot.items():
                torch.testing.assert_close(parameters[key], value)
            for value in parameters.values():
                value.add_(2.)
            for key, value in cpu_agent.get_parameters().items():
                torch.testing.assert_close(value, snapshot[key])

    def _assert_fixed_cluster_training(self, device):
        env, times = fixed_mobile_cluster(default_simulation_params(), 66, num_stas=2, num_aps=2)
        options = {'AQL': {'num_uniform_samples': 2, 'num_proposal_samples': 3}}
        results = compare_architectures(env, times, 2, 30, seed=123, device=device,
                                        agent_options=options, progress=False)
        self.assertEqual(set(results), {'DQA', 'DQN', 'AQL'})
        self.assertEqual(options, {'AQL': {'num_uniform_samples': 2, 'num_proposal_samples': 3}})
        for name, result in results.items():
            with self.subTest(architecture=name, device=device):
                agent = result['agent']
                actual_device = next(agent.policy_net.parameters()).device
                self.assertEqual(actual_device.type, torch.device(device).type)
                self.assertEqual(result['device'], str(agent.device))
                self.assertEqual(agent.step_count, 11)
                self.assertEqual(len(agent.replay_buffer), 60)
                self.assertEqual(len(result['episode_rewards']), 2)
                self.assertEqual(result['evaluation_time'], times[60])
                for key in ('episode_rewards', 'evaluation_reward', 'training_seconds', 'evaluation_seconds'):
                    self.assertTrue(np.isfinite(result[key]).all())
                self.assertGreaterEqual(result['training_seconds'], 0.)
                self.assertGreaterEqual(result['evaluation_seconds'], 0.)
                for network in (agent.policy_net, agent.target_net):
                    for value in (*network.parameters(), *network.buffers()):
                        self.assertEqual(value.device, actual_device)
                        self.assertTrue(torch.isfinite(value).all().item())
                replay = agent._sample_replay()
                self.assertEqual(len(replay), 7 if name == 'AQL' else 5)
                for tensor in replay:
                    self.assertEqual(tensor.device, actual_device)
                    self.assertTrue(torch.isfinite(tensor).all().item())
                self.assertEqual(replay[1].dtype, torch.long)
                self._assert_optimizer_device(agent.optimizer, actual_device)
                if name == 'DQA':
                    self.assertEqual(agent._action_encodings().device, actual_device)
                if name == 'AQL':
                    self.assertEqual(agent.policy_net.proposal.powers.device, actual_device)
                    candidates = agent.sample_candidates(replay[0])
                    self.assertEqual(candidates.device, actual_device)
                    self.assertEqual(candidates.shape, (agent.batch_size, 5))
                    self.assertTrue(((0 <= candidates) & (candidates < agent.action_space_size)).all().item())
                    self.assertEqual(replay[5].dtype, torch.long)
                    self.assertEqual(replay[6].dtype, torch.long)
                    self.assertTrue(np.isfinite(list(agent.last_losses.values())).all())
                    self._assert_optimizer_device(agent.proposal_optimizer, actual_device)
                self._assert_portable_copy_and_inference(agent)

    def test_cpu_training_evaluation_and_portable_parameters(self):
        self._assert_fixed_cluster_training('cpu')

    def test_auto_cpu_fallback_and_per_agent_override(self):
        env, times = fixed_mobile_cluster(default_simulation_params(), 3, num_stas=2, num_aps=2)
        options = {'AQL': {'device': torch.device('cpu')}}
        with patch('rl_common.torch.cuda.is_available', return_value=False):
            results = compare_architectures(env, times, 1, 2, device='auto',
                                            agent_options=options, progress=False)
        for result in results.values():
            self.assertEqual(result['agent'].device, torch.device('cpu'))
            self.assertEqual(result['device'], 'cpu')
        self.assertEqual(options, {'AQL': {'device': torch.device('cpu')}})

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is not available')
    def test_cuda_training_evaluation_and_cpu_checkpoint_reload(self):
        self._assert_fixed_cluster_training(f'cuda:{torch.cuda.current_device()}')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is not available')
    def test_cuda_seed_order_and_per_agent_cpu_override(self):
        env, times = fixed_mobile_cluster(default_simulation_params(), 12, num_stas=2, num_aps=2)
        options = {'AQL': {'batch_size': 4}, 'DQN': {'batch_size': 4, 'device': 'cpu'}}
        first = compare_architectures(env, times, 1, 8, architectures=('AQL', 'DQN'),
                                      seed=123, device='cuda', agent_options=options, progress=False)
        second = compare_architectures(env, times, 1, 8, architectures=('DQN', 'AQL'),
                                       seed=123, device='cuda', agent_options=options, progress=False)
        for result in (first, second):
            self.assertEqual(result['DQN']['device'], 'cpu')
            self.assertEqual(result['AQL']['agent'].device.type, 'cuda')
        for key in ('episode_rewards', 'evaluation_reward'):
            np.testing.assert_array_equal(first['AQL'][key], second['AQL'][key])
        before, after = first['AQL']['agent'].get_parameters(), second['AQL']['agent'].get_parameters()
        for key in before:
            torch.testing.assert_close(before[key], after[key], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()

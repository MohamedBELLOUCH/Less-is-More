from scenario_generation import generate_and_save_scenario
"""Architecture compatibility and shared learning/collaboration regression checks."""

import copy
import pickle
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

import DQLMultiMDP
from DQA_architecture import DQA, DQA_Agent, DQA_Subcontroller
from DQN_architecture import DQN, DQN_Agent, DQN_Subcontroller
from AQL_architecture import AQL_Subcontroller
from architectures import architecture_classes, make_q_network
from qdb import QDBMS
from scenario_generation import decision_times
from simulation import simulate_collaboration
from wlan_parameters import default_simulation_params
from test_simulations import make_scenario, XI
from fixed_cluster import fixed_mobile_cluster, compare_architectures


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(22)
        random.seed(22)
        torch.manual_seed(22)

    def test_dqn_shape_relu_and_output_action_indexing(self):
        for n, m in [(2, 2), (3, 3), (5, 3)]:
            network = make_q_network(n, m, 'DQN')
            self.assertEqual(network(torch.zeros(4, n*m+n+m)).shape, (4, m**n))
            self.assertEqual(sum(isinstance(layer, nn.ReLU) for layer in network.network), 2)
        env = SimpleNamespace(num_stas=2, num_aps=2)
        agent = DQN_Agent(env, make_q_network(2, 2, 'DQN').get_parameters(), 0)
        with torch.no_grad():
            for parameter in agent.policy_net.parameters():
                parameter.zero_()
            agent.policy_net.network[-1].bias.copy_(torch.tensor([-3., 9., 2., 1.]))
        self.assertEqual(agent.select_action(np.zeros(8), False), 1)
        values = agent._selected_action_values(torch.zeros(2, 8), torch.tensor([1, 3]))
        torch.testing.assert_close(values, torch.tensor([9., 1.]))
        with torch.no_grad():
            agent.policy_net.network[-1].bias.zero_()
        self.assertEqual(agent.select_action(np.zeros(8), False), 0)

    def test_vanilla_bellman_target_terminal_mask_and_target_sync(self):
        env = SimpleNamespace(num_stas=2, num_aps=2)
        agent = DQN_Agent(env, make_q_network(2, 2, 'DQN').get_parameters(), .8,
                          gamma=.5, batch_size=2, epsilon_decay=.5, target_update_freq=2)
        with torch.no_grad():
            for net in [agent.policy_net, agent.target_net]:
                for p in net.parameters():
                    p.zero_()
            # Online argmax is 0, target argmax is 3: vanilla DQN must use target max.
            agent.policy_net.network[-1].bias.copy_(torch.tensor([5., 1., 2., 3.]))
            agent.target_net.network[-1].bias.copy_(torch.tensor([10., 20., 30., 40.]))
        for _ in range(2):
            agent.replay_buffer.push(np.zeros(8), 0, 0, np.zeros(8), False)
        sample = (torch.zeros(2, 8), torch.tensor([2, 0]), torch.tensor([1., 3.]),
                  torch.zeros(2, 8), torch.tensor([0., 1.]))
        criterion = Mock(wraps=nn.MSELoss())
        with patch.object(agent.replay_buffer, 'sample', return_value=sample), \
             patch('rl_common.nn.MSELoss', return_value=criterion):
            agent.train_step()
        predicted, target = criterion.call_args.args
        torch.testing.assert_close(predicted.detach(), torch.tensor([2., 5.]))
        torch.testing.assert_close(target, torch.tensor([21., 3.]))
        self.assertEqual(agent.step_count, 1)
        self.assertAlmostEqual(agent.epsilon, .4)
        torch.testing.assert_close(agent.target_net.network[-1].bias, torch.tensor([10., 20., 30., 40.]))
        with patch.object(agent.replay_buffer, 'sample', return_value=sample):
            agent.train_step()
        self.assertEqual(agent.step_count, 2)
        for key, value in agent.policy_net.state_dict().items():
            torch.testing.assert_close(value, agent.target_net.state_dict()[key])

    def test_dqa_network_and_parameter_layout_are_preserved(self):
        network = DQA(15, 9)
        self.assertEqual(list(network.state_dict()),
                         ['network.0.weight', 'network.0.bias', 'network.1.weight', 'network.1.bias'])
        self.assertEqual(network.network[0].weight.shape, (24, 24))
        self.assertEqual(network.network[1].weight.shape, (1, 24))
        self.assertFalse(any(isinstance(layer, nn.ReLU) for layer in network.network))
        states, actions = torch.rand(3, 15), torch.rand(3, 9)
        torch.testing.assert_close(network(states, actions), network.network(torch.cat([states, actions], 1)))

    def test_parameter_copies_and_architecture_databases(self):
        for architecture in ['DQA', 'DQN', 'AQL']:
            database = QDBMS(3, 3, architecture)
            network = make_q_network(3, 3, architecture)
            parameters = database.request_model((3, 3))[0][0]
            network.update_parameters(parameters)
            with torch.no_grad():
                next(network.parameters()).add_(10)
            stored = database.request_model((3, 3))[0][0]
            self.assertTrue(all(torch.equal(v, stored[k]) for k, v in parameters.items()))
        with self.assertRaises(RuntimeError):
            make_q_network(3, 3, 'DQN').update_parameters(make_q_network(3, 3, 'DQA').get_parameters())

    def test_invalid_architecture_fails_before_simulation(self):
        for architecture in ['ADQ', '', None, 5]:
            with self.subTest(architecture=architecture), self.assertRaises(ValueError):
                architecture_classes(architecture)

    def test_saved_legacy_names_and_subcontroller_field_migrate(self):
        for name, expected in [('DQN', DQA), ('DQNAgent', DQA_Agent),
                               ('DQL_MultiMDP_Agent', DQA_Subcontroller)]:
            self.assertIs(pickle.loads(f'cDQLMultiMDP\n{name}\n.'.encode()), expected)
        template = DQA_Subcontroller((0, 0, 0), 0, 2, [0, 1], [0, 1], 3)
        legacy = type('DQL_MultiMDP_Agent', (), {'__module__': 'DQLMultiMDP'})
        old = legacy()
        old.__dict__.update(template.__dict__)
        old.DQN_agent = old.__dict__.pop('agent')
        with patch.object(DQLMultiMDP, 'DQL_MultiMDP_Agent', legacy):
            payload = pickle.dumps(old)
        restored = pickle.loads(payload)
        self.assertIsInstance(restored, DQA_Subcontroller)
        self.assertIsNone(restored.agent)
        self.assertIsNone(restored.DQN_agent)
        self.assertEqual(restored.MDP_class, (2, 2))

    def test_dqn_true_collaboration_reuses_dqa_scenario_without_mutation(self):
        scenario = make_scenario(interactions=60, episode_length=10)
        original = pickle.dumps(scenario)
        with patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
            result = simulate_collaboration(scenario, architecture='DQN', raw=True)
        self.assertEqual(result[0], 3)
        for controller in result[5].values():
            self.assertIsInstance(controller, DQN_Subcontroller)
            self.assertIsInstance(controller.agent, DQN_Agent)
            self.assertGreater(controller.agent.step_count, 0)
            self.assertEqual(len(controller.rewards_history), 60)
            self.assertTrue(np.isfinite(controller.rewards_history).all())
        self.assertEqual(pickle.dumps(scenario), original)

    def test_dqn_approximate_collaboration_has_matching_models_without_training(self):
        scenario = make_scenario()
        scenario['simulation_params']['architecture'] = 'DQN'
        with patch('rl_common.Simulator1D') as simulator, \
             patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
            simulator.return_value.sim_path.return_value = np.array([8., 10., 12.])
            result = simulate_collaboration(scenario, approximate=True, Xi=XI,
                                           threshold_sequences={(2, 2): [0, 0]})
        for controller in result[5].values():
            self.assertIsInstance(controller.agent.policy_net, DQN)
            self.assertEqual(controller.agent.step_count, 0)
        # A subsequent equal-quality update fails the strict zero-threshold gate.
        self.assertEqual(result[0], 2)

    def test_both_generators_construct_requested_subcontroller(self):
        scenario = make_scenario()
        stas, aps = scenario['STAs'][:2], scenario['APs'][:2]
        class Timeline:
            def __iter__(self):
                yield 0., stas, aps
        timeline = Timeline()
        timeline.stas, timeline.aps = stas, aps
        for name, controller_class in [('DQN', DQN_Subcontroller), ('AQL', AQL_Subcontroller)]:
            with self.subTest(architecture=name):
                params = dict(controller_capacity=(2, 2), mdp_horizons={(2, 2): 0},
                              time_step=1, simulation_time_horizon=2, architecture=name)
                _, _, controllers, _, _ = decision_times(stas, aps, params)
                self.assertTrue(controllers)
                self.assertTrue(all(isinstance(c, controller_class) for c in controllers.values()))
                with patch('scenario_generation.field_from_params', return_value=None), \
                     patch('scenario_generation.scenario_initialization', return_value=(stas, aps)):
                    result = generate_and_save_scenario(params, save=False)
                self.assertTrue(all(isinstance(c, controller_class)
                                    for c in result['subcontrollers_agents'].values()))

    def test_side_by_side_comparison_uses_same_motion_and_demand_draws(self):
        params = default_simulation_params()
        params['sta_base_params']['data_rates'] = [10, 30, 50]
        env, times = fixed_mobile_cluster(params, 90, beta=.001)
        original = pickle.dumps(env)
        options = {'aql': {'num_uniform_samples': 2, 'num_proposal_samples': 3}}
        results = compare_architectures(env, times, 2, 30, seed=123, agent_options=options)
        self.assertEqual(pickle.dumps(env), original)
        self.assertEqual(set(results), {'DQA', 'DQN', 'AQL'})
        self.assertEqual(results['AQL']['agent'].num_uniform_samples, 2)
        self.assertEqual(results['AQL']['agent'].num_proposal_samples, 3)
        self.assertEqual(options, {'aql': {'num_uniform_samples': 2, 'num_proposal_samples': 3}})
        for result in results.values():
            self.assertEqual(result['environment'].beta, .001)
            self.assertEqual(len(result['episode_rewards']), 2)
            self.assertEqual(result['evaluation_time'], times[60])
            self.assertEqual(result['sta_throughputs_mbps'].shape, (3,))
            self.assertTrue(np.isfinite(result['mean_throughput_mbps']).all())
            self.assertEqual(result['agent'].step_count, 11)  # Evaluation does not train.
            self.assertTrue(np.isfinite(result['evaluation_reward']).all())
            for before, after in zip(env.stas, result['environment'].stas):
                np.testing.assert_array_equal(list(before.trajectory.values()), list(after.trajectory.values()))
        reference = results['DQA']['agent'].replay_buffer.buffer
        self.assertGreater(np.unique(np.stack([row[0][9:12] for row in reference])).size, 1)
        for name in ('DQN', 'AQL'):
            buffer = results[name]['agent'].replay_buffer.buffer
            self.assertEqual(len(reference), len(buffer))
            for a, b in zip(reference, buffer):
                np.testing.assert_array_equal(a[0][9:12], b[0][9:12])  # Required rates.
                np.testing.assert_array_equal(a[0][:9], b[0][:9])  # Radio/mobility state.
                np.testing.assert_array_equal(a[3][9:12], b[3][9:12])  # Next required rates.
            self.assertIsNot(results['DQA']['environment'].stas[0], results[name]['environment'].stas[0])
        swapped = compare_architectures(env, times, 2, 30, architectures=('AQL', 'DQN', 'DQA'),
                                        seed=123, agent_options=options)
        for name in results:
            np.testing.assert_array_equal(results[name]['episode_rewards'], swapped[name]['episode_rewards'])
            np.testing.assert_array_equal(results[name]['evaluation_reward'], swapped[name]['evaluation_reward'])
            np.testing.assert_array_equal(results[name]['evaluation_action'], swapped[name]['evaluation_action'])
            np.testing.assert_array_equal(results[name]['sta_throughputs_mbps'],
                                          swapped[name]['sta_throughputs_mbps'])


if __name__ == '__main__':
    unittest.main()

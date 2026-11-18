"""Verify experimental controls without generating scenarios or training models."""

from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiment_analysis import transfer_learning as module
from experiment_analysis.paper_metrics import class_paper_metrics


class LayoutTransferTests(unittest.TestCase):
    def test_confidence_intervals_use_runs_and_sample_variance(self):
        # t_(0.95, 2) = 2.919985580355516; columns are episodes, rows are runs.
        samples = np.array([[1., 2.], [2., 4.], [3., 6.]])
        stats = module.mean_confidence_interval(samples)
        half_width = 2.919985580355516 * np.array([1., 2.]) / np.sqrt(3)
        np.testing.assert_allclose(stats['mean'], [2., 4.])
        np.testing.assert_allclose(stats['lower'], [2., 4.] - half_width)
        np.testing.assert_allclose(stats['upper'], [2., 4.] + half_width)
        self.assertEqual(stats['n_runs'], 3)
        self.assertEqual(stats['confidence'], .9)
        # Common between-run variation cancels when paired differences are taken first.
        paired = module.mean_confidence_interval((samples + 2) - samples)
        np.testing.assert_array_equal(paired['lower'], [2., 2.])
        np.testing.assert_array_equal(paired['upper'], [2., 2.])
        for bad in ([1.], [[1.], [float('nan')]], 3.):
            with self.assertRaises(ValueError):
                module.mean_confidence_interval(bad)

    def test_repetitions_use_disjoint_seeds_and_fresh_runs(self):
        params = {'nested': {'value': 3}}
        calls = []

        def fake_run(config, **kwargs):
            self.assertEqual(config, params)
            calls.append(kwargs)
            config['nested']['value'] = -1
            return {'seed': kwargs['seed'], 'source': {'episode_rewards': np.arange(10)},
                    'layout_a': object(), 'layout_b': object()}

        with patch.object(module, 'run_layout_transfer_experiment', side_effect=fake_run):
            runs = module.run_layout_transfer_repetitions(
                params, n_runs=3, base_seed=42, progress=False,
                episodes=10, branch_epsilon=.1)
        self.assertEqual([row['seed'] for row in runs], [42, 48, 54])
        self.assertEqual(len({seed for run in runs for seed in range(run['seed'], run['seed'] + 6)}), 18)
        self.assertTrue(all('layout_a' not in run and 'layout_b' not in run for run in runs))
        self.assertTrue(all(call['episodes'] == 10 and call['branch_epsilon'] == .1 for call in calls))
        self.assertEqual(params['nested']['value'], 3)
        with patch.object(module, 'run_layout_transfer_experiment') as runner:
            for options in ({'n_runs': 1}, {'n_runs': True}, {'base_seed': 2**32 - 7}, {'seed': 0}):
                with self.assertRaises(ValueError):
                    module.run_layout_transfer_repetitions(params, progress=False, **options)
            runner.assert_not_called()

    def test_shared_layout_and_only_parameters_transferred(self):
        calls, layouts = [], []

        def make_layout(params, steps, num_stas, num_aps, beta):
            self.assertEqual((steps, num_stas, num_aps, beta), (1000, 5, 3, 2.))
            env = SimpleNamespace(
                num_stas=5, num_aps=3, beta=beta,
                stas=[SimpleNamespace(data_rates=[10, 30, 50]) for _ in range(5)],
                aps=[SimpleNamespace(position=np.random.rand(3),
                                     central_freq=float(np.random.rand())) for _ in range(3)])
            layouts.append(deepcopy(env))
            return env, np.arange(steps + 1) * .07075

        class Agent:
            def __init__(self, env, initial_parameters, epsilon_start, **kwargs):
                self.env, self.parameters = env, deepcopy(initial_parameters)
                self.epsilon = epsilon_start
                calls.append({'env': deepcopy(env), 'initial': deepcopy(initial_parameters),
                              'epsilon': epsilon_start, 'options': kwargs})

            def train(self, episodes, max_steps, *, decision_times, verbose, progress):
                calls[-1].update(episodes=episodes, steps=max_steps,
                                 times=decision_times.copy(),
                                 draws=(random.random(), np.random.rand(), torch.rand(1).item()))
                self.parameters['weight'] += 100
                self.env.required_rates[:] = -99  # Must not leak into any other run/layout.
                self.epsilon = .3
                return list(np.arange(episodes) + len(calls))

            def get_parameters(self):
                return self.parameters

        params = {'beta': 2., 'controller_capacity': (7, 3)}
        before_params = deepcopy(params)
        py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        with patch.object(module, 'fixed_mobile_cluster', side_effect=make_layout), \
                patch.object(module, 'class_architectures', return_value={(5, 3): 'DQA'}), \
                patch.object(module, 'architecture_classes', return_value=(None, Agent, None)), \
                patch.object(module, 'make_q_network', side_effect=lambda *args:
                             SimpleNamespace(get_parameters=lambda: {'weight': torch.rand(2)})):
            result = module.run_layout_transfer_experiment(params, progress=False)
        self.assertEqual(params, before_params)
        self.assertEqual(random.getstate(), py_state)
        self.assertEqual(np.random.get_state()[0], np_state[0])
        np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
        self.assertEqual(np.random.get_state()[2:], np_state[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(layouts), 2)
        for call in calls:
            self.assertEqual((call['episodes'], call['steps']), (10, 100))
            self.assertEqual(len(call['times']), 1001)
        self.assertTrue(torch.equal(calls[1]['initial']['weight'], result['source']['final_parameters']['weight']))
        self.assertFalse(torch.equal(calls[1]['initial']['weight'], calls[2]['initial']['weight']))
        self.assertEqual(calls[1]['epsilon'], .3)
        self.assertEqual(calls[1]['epsilon'], calls[2]['epsilon'])
        self.assertEqual(calls[1]['draws'], calls[2]['draws'])
        np.testing.assert_array_equal(calls[1]['env'].required_rates, calls[2]['env'].required_rates)
        np.testing.assert_array_equal(calls[1]['times'], calls[2]['times'])
        for a, b, c in zip(calls[0]['env'].aps, calls[1]['env'].aps, calls[2]['env'].aps):
            self.assertFalse(np.array_equal(a.position, b.position))
            np.testing.assert_array_equal(b.position, c.position)
            self.assertEqual(a.central_freq, b.central_freq)
        self.assertTrue(np.all(result['layout_b'].required_rates >= 0))
        transfer, restart = module.parameter_transfer_audit(result)
        self.assertTrue(transfer['equals_source_final'])
        self.assertFalse(restart['equals_source_final'])
        self.assertFalse(transfer['shares_source_storage'])
        self.assertFalse(restart['shares_source_storage'])

    def test_real_agents_load_independent_parameters_without_training(self):
        # Exercise the actual constructor and tensor storage, not the stub above.
        from architectures import architecture_classes, make_q_network
        env = SimpleNamespace(num_stas=5, num_aps=3)
        for architecture in ('DQA', 'DQN', 'AQL'):
            with self.subTest(architecture=architecture), module._seeded(42):
                _, agent_class, _ = architecture_classes(architecture)
                source = make_q_network(5, 3, architecture).get_parameters()
                random_weights = make_q_network(5, 3, architecture).get_parameters()
                transfer = agent_class(env, deepcopy(source), .4, device='cpu')
                restart = agent_class(env, deepcopy(random_weights), .4, device='cpu')
                checkpoint = deepcopy(source)
                for agent, expected in [(transfer, source), (restart, random_weights)]:
                    policy = agent.policy_net.state_dict()
                    target = agent.target_net.state_dict()
                    self.assertEqual(len(agent.replay_buffer), 0)
                    self.assertEqual(len(agent.optimizer.state), 0)
                    self.assertEqual(agent.step_count, 0)
                    for key in expected:
                        self.assertTrue(torch.equal(policy[key], expected[key]))
                        self.assertTrue(torch.equal(target[key], expected[key]))
                        self.assertNotEqual(policy[key].data_ptr(), expected[key].data_ptr())
                        self.assertNotEqual(policy[key].data_ptr(), target[key].data_ptr())
                        self.assertNotEqual(policy[key].data_ptr(),
                                            (restart if agent is transfer else transfer).policy_net.state_dict()[key].data_ptr())
                # Mutating one live model cannot affect either checkpoint or the other branch.
                with torch.no_grad():
                    next(transfer.policy_net.parameters()).add_(1.)
                for key in source:
                    self.assertTrue(torch.equal(source[key], checkpoint[key]))
                    self.assertTrue(torch.equal(restart.policy_net.state_dict()[key], random_weights[key]))

    def test_scores_match_existing_paper_metric(self):
        for first, second in [([1, 3, 4], [0, 2, 5]), ([2, 2], [2, 2]),
                              ([-4, -2], [-3, -1])]:
            history = [dict(MDP_class=(5, 3), scheduled_upload_reached=True,
                            scheduled_upload_time=i, upload_gate_passed=False,
                            cumulative_rewards=r) for i, r in enumerate([first, second], 1)]
            expected = class_paper_metrics(dict(
                target_class=(5, 3), history=history, training_end_time=2,
                qdb=SimpleNamespace(QDB={(5, 3): [({'weight': torch.zeros(1)}, 0)]})))
            actual = module.two_visit_performance(first, second)
            self.assertAlmostEqual(actual['learning_performance'], expected['learning_performance'])
        # With the same bounds, lower rewards must get a lower score.
        self.assertLess(module.two_visit_performance([1, 5], [1, 2])['learning_performance'],
                        module.two_visit_performance([1, 5], [3, 4])['learning_performance'])

    def test_demand_trace_is_used_by_shared_state_implementation(self):
        env = SimpleNamespace(num_stas=2)
        cluster = module.RecordedDemandCluster(env, [0., .1], [[10, 30], [50, 10]])
        with patch.object(module.Cluster_Environment, '_get_state',
                          side_effect=lambda t, required_rates: required_rates.copy()):
            np.testing.assert_array_equal(cluster._get_state(.1), [50, 10])
            np.testing.assert_array_equal(cluster._get_state(.1), [50, 10])
            with self.assertRaises(ValueError):
                cluster._get_state(.2)

    def test_invalid_controls_fail_before_generation(self):
        with patch.object(module, 'fixed_mobile_cluster') as generator:
            for kwargs in ({'episodes': 0}, {'steps_per_episode': True},
                           {'branch_epsilon': 1.1}, {'seed': -1}):
                with self.assertRaises(ValueError):
                    module.run_layout_transfer_experiment({}, **kwargs)
            generator.assert_not_called()

    def test_notebook_cells_compile_and_use_shared_simulation(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / 'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
        cells = [c for c in notebook['cells'] if c.get('id', '').startswith('exp1-transfer-')]
        self.assertEqual({cell['id'] for cell in cells}, {
            'exp1-transfer-notes', 'exp1-transfer-controls',
            'exp1-transfer-run', 'exp1-transfer-plots'})
        for cell in cells:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                # User-executed outputs are valid historical artifacts. Checking
                # the code must not require clearing those results.
                if cell['id'] == 'exp1-transfer-run':
                    self.assertIn('Simulate(', ''.join(cell['source']))


if __name__ == '__main__':
    unittest.main()

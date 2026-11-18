"""Checkpoint probes must measure policies without changing their training."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from simulation_parameters import default_simulation_params
from spatial_reuse_dqn import DQNConfig
from spatial_reuse_dqn.slot_environment import generate_sr_scenario
from spatial_reuse_dqn.toy_experiment import train_spatial_reuse, training_slot_budget


class LearningProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.budget = training_slot_budget(4, 2, 2, 5)
        cls.scenario = generate_sr_scenario(default_simulation_params(), cls.budget + 20,
                                            seed=0, progress=False)
        cls.config = DQNConfig(observation_dim=2, action_count=5, hidden_sizes=(4,),
                               batch_size=2, replay_capacity=16, target_update_interval=2)
        cls.options = dict(episodes=4, control_slots=2, history_length=2,
                           cca_thresholds_dbm=[-82., -58., -55., -52., -48.],
                           agent_config=cls.config, progress=False, seed=0)

    def test_probes_leave_both_training_cadences_identical(self):
        for pattern in ('InstL', 'EpL'):
            with self.subTest(pattern=pattern):
                plain = train_spatial_reuse(self.scenario, learning_pattern=pattern, **self.options)
                checked = train_spatial_reuse(
                    self.scenario, learning_pattern=pattern, **self.options,
                    probe_start_slot=self.budget + 2, probe_interval=2, probe_duration=.08)
                for key in ('episode_rewards', 'episode_epsilons', 'episode_updates',
                            'episode_losses', 'mean_decision_rewards'):
                    np.testing.assert_array_equal(plain[key], checked[key])
                for a, b in zip(plain['agents'], checked['agents']):
                    self.assertEqual(a.transition_count, b.transition_count)
                    self.assertEqual(a.update_count, b.update_count)
                    self.assertEqual(a._action_rng.getstate(), b._action_rng.getstate())
                    self.assertTrue(b.online_network.training)
                    self.assertTrue(all(p.requires_grad for p in b.online_network.parameters()))
                    for name, value in a.online_network.state_dict().items():
                        torch.testing.assert_close(value, b.online_network.state_dict()[name], rtol=0, atol=0)
                self.assertEqual(plain['training_end_slot'], checked['training_end_slot'])
                np.testing.assert_array_equal(plain['environment'].queued_bits, checked['environment'].queued_bits)
                probes = checked['checkpoint_probes']
                self.assertEqual([p['completed_sweeps'] for p in probes], [0, 2, 4])
                for p in probes:
                    np.testing.assert_array_equal(p['fixed_cca_cell_throughputs_mbps'], probes[0]['fixed_cca_cell_throughputs_mbps'])
                    for key in ('policy', 'fixed_cca'):
                        self.assertAlmostEqual(p[key + '_cell_throughputs_mbps'].sum(),
                                               p[key + '_network_throughput_mbps'])
                        self.assertTrue(np.all(p[key + '_cell_throughputs_mbps'] >= 0))
                np.testing.assert_allclose(checked['mean_decision_rewards'],
                                           checked['episode_rewards'] / checked['episode_decisions'])

    def test_per_ap_exploration_configs_preserve_native_clocks(self):
        configs = [replace(self.config, epsilon_decay=.01 * (i + 1)) for i in range(3)]
        options = dict(self.options, agent_config=configs)
        for pattern in ('InstL', 'EpL'):
            result = train_spatial_reuse(self.scenario, learning_pattern=pattern, **options)
            for ap, agent in enumerate(result['agents']):
                clock = agent.transition_count if pattern == 'InstL' else 4
                self.assertAlmostEqual(agent.epsilon, np.exp(-configs[ap].epsilon_decay * clock))
                self.assertEqual(agent.config.seed, ap)

    def test_reject_overlapping_short_or_invalid_probe(self):
        for options in (
            dict(probe_start_slot=1),
            dict(probe_start_slot=self.budget, probe_duration=1.),
            dict(probe_start_slot=self.budget, probe_duration=.015),
            dict(probe_start_slot=self.budget, probe_duration=float('nan')),
            dict(probe_start_slot=self.budget, probe_interval=0),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                train_spatial_reuse(self.scenario, **self.options, **options)
        with self.assertRaises(ValueError):
            train_spatial_reuse(self.scenario, **dict(self.options, agent_config=[self.config]))


if __name__ == '__main__':
    unittest.main()

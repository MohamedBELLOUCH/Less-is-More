"""Four-way frozen InstL evaluation on a common max-RSSI scenario continuation."""
import copy
from contextlib import ExitStack
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulation_parameters import default_simulation_params
from spatial_reuse_dqn import DQNConfig, InstantDQNAgent
from spatial_reuse_dqn.slot_environment import generate_sr_scenario, SpatialReuseEnvironment
from spatial_reuse_dqn.toy_experiment import train_instant_learning, evaluate_sr_policies


class FrozenFederationTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.scenario = generate_sr_scenario(default_simulation_params(), 2000, seed=0, progress=False)
        config = DQNConfig(architecture='DQA', observation_dim=4, action_count=3,
                            hidden_sizes=(6,), batch_size=1, replay_capacity=16)
        self.runs = {}
        for q in (None, 100, 500):
            label = 'InstL (no federation)' if q is None else f'InstL (Q={q})'
            self.runs[label] = train_instant_learning(
                self.scenario, episodes=2, control_slots=100, history_length=4,
                cca_thresholds_dbm=(-82., -55., -48.), agent_config=config,
                common_initial_model=True, federation_interval_slots=q, seed=0, progress=False)

    def test_all_four_policies_share_future_inputs_and_models_remain_frozen(self):
        snapshots = {
            name: {
                'env': pickle.dumps(run['environment']), 'events': copy.deepcopy(run['federation_events']),
                'agents': [{
                    'online': copy.deepcopy(agent.online_network.state_dict()),
                    'target': copy.deepcopy(agent.target_network.state_dict()),
                    'optimizer': copy.deepcopy(agent.optimizer.state_dict()),
                    'replay': pickle.dumps(agent.replay.state_dict()),
                    'rng': agent._action_rng.getstate(),
                    'counts': (agent.transition_count, agent.update_count, agent.epsilon),
                } for agent in run['agents']],
            } for name, run in self.runs.items()
        }
        reference = next(iter(self.runs.values()))
        neutral = SpatialReuseEnvironment(self.scenario, history_length=4)
        neutral.advance(reference['training_end_slot'])
        with ExitStack() as stack:
            for target in (
                'spatial_reuse_dqn.toy_experiment.average_local_models',
                'spatial_reuse_dqn.federation.average_local_models',
                'torch.optim.Adam.step',
            ):
                stack.enter_context(patch(target, side_effect=AssertionError('Evaluation must remain frozen')))
            stack.enter_context(patch.object(InstantDQNAgent, 'observe', side_effect=AssertionError('Frozen')))
            result = evaluate_sr_policies(self.runs, duration=6., progress=False,
                                           baseline_label='Max-RSSI (fixed CCA)')
        self.assertEqual(list(result), [*self.runs, 'Max-RSSI (fixed CCA)'])
        baseline = result['Max-RSSI (fixed CCA)']
        self.assertEqual(baseline['agents'], [])
        np.testing.assert_array_equal(baseline['cca_history_dbm'], -82.)
        for label, measured in result.items():
            self.assertEqual(len(measured['evaluation_times']), 600)
            self.assertEqual(measured['evaluation_start_time'], reference['training_end_time'])
            for key in ('evaluation_times', 'required_rates_mbps', 'associations'):
                np.testing.assert_array_equal(measured[key], baseline[key])
            np.testing.assert_array_equal(measured['initial_queued_bits'], neutral.queued_bits)
            np.testing.assert_array_equal(measured['initial_histories'], neutral.histories)
            self.assertEqual(measured['initial_state_source'], 'fixed_cca_continuation')
            self.assertAlmostEqual(measured['window_mean_throughput_mbps'], measured['sta_throughputs_mbps'].mean())
            self.assertAlmostEqual(measured['window_network_throughput_mbps'],
                                   measured['sta_throughputs_mbps'].sum(axis=1).mean())
            for ap, frozen in enumerate(measured['agents']):
                before = snapshots[label]['agents'][ap]
                torch.testing.assert_close(frozen.online_network.state_dict(), before['online'], rtol=0, atol=0)
                torch.testing.assert_close(frozen.target_network.state_dict(), before['target'], rtol=0, atol=0)
                torch.testing.assert_close(frozen.optimizer.state_dict(), before['optimizer'], rtol=0, atol=0)
                self.assertEqual(pickle.dumps(frozen.replay.state_dict()), before['replay'])
                self.assertEqual(frozen._action_rng.getstate(), before['rng'])
                self.assertEqual((frozen.transition_count, frozen.update_count, frozen.epsilon), before['counts'])
                self.assertFalse(frozen.online_network.training)
                self.assertTrue(all(not p.requires_grad for p in frozen.online_network.parameters()))
        for name, run in self.runs.items():
            self.assertEqual(pickle.dumps(run['environment']), snapshots[name]['env'])
            self.assertEqual(run['federation_events'], snapshots[name]['events'])
            for ap, agent in enumerate(run['agents']):
                torch.testing.assert_close(agent.online_network.state_dict(), snapshots[name]['agents'][ap]['online'], rtol=0, atol=0)
                self.assertTrue(agent.online_network.training)

    def test_custom_names_still_require_matching_scenario_cutoff_and_protocol(self):
        base = self.runs['InstL (no federation)']
        other = self.runs['InstL (Q=100)']
        for field, value in (
            ('scenario', copy.copy(self.scenario)),
            ('training_end_slot', other['training_end_slot'] - 1),
            ('control_slots', 99),
            ('cca_thresholds_dbm', (-82., -54., -48.)),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate_sr_policies({'local': base, 'federated': dict(other, **{field: value})},
                                     duration=.1, progress=False)

    def test_invalid_labels_are_rejected_and_canonical_names_remain_checked(self):
        base = next(iter(self.runs.values()))
        for label in ('', '  ', None, 'InstL (no federation)'):
            with self.subTest(label=label), self.assertRaises(ValueError):
                evaluate_sr_policies(self.runs, duration=.1, progress=False, baseline_label=label)
        for label in ('', '  ', 100):
            with self.subTest(label=label), self.assertRaises(ValueError):
                evaluate_sr_policies({label: base}, duration=.1, progress=False)
        with self.assertRaisesRegex(ValueError, 'learning_pattern'):
            evaluate_sr_policies({'EpL': base}, duration=.1, progress=False)


if __name__ == '__main__':
    unittest.main()

"""Isolated spatial reuse: shared physics, feasible airtime, and frozen comparison."""

import copy
import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulation_parameters import default_simulation_params
from spatial_reuse_dqn import DQNConfig, InstantDQNAgent
from spatial_reuse_dqn.toy_environment import (
    SpatialReuseEnvironment, admissible_transmitters, generate_sr_scenario,
    sinr_to_rate_mbps,
)
from spatial_reuse_dqn.toy_experiment import (
    evaluate_sr_policies, train_instant_learning, training_slot_budget,
)


def _radio_fixture(slots=8):
    """Three strongly connected AP/STA pairs whose APs can sense each other."""
    scenario = generate_sr_scenario(default_simulation_params(), slots, num_stas=3,
                                    seed=8, progress=False)
    scenario.associations[:] = np.arange(3)
    scenario.demands_mbps[:] = 1000.  # Saturate this fixture, not the notebook.
    scenario.received_power_mw[:] = 1e-10
    for slot in range(slots):
        power = scenario.received_power_mw[slot]
        power[:3, :3] = 1e-7  # -70 dBm: sensed at -82, reusable at -62.
        power[3:, 3:] = 1e-7
        np.fill_diagonal(power, 0.)
        for ap in range(3):
            power[ap, 3 + ap] = power[3 + ap, ap] = 1e-3
        scenario.priorities[slot] = np.arange(6)
    return scenario


def _global_rng_snapshot():
    return pickle.dumps((np.random.get_state(), random.getstate())), torch.get_rng_state().clone()


def _agent_snapshot(agent):
    """Include optimizer/replay/RNG state, not only greedy network weights."""
    return {
        'online': {k: v.detach().cpu().clone() for k, v in agent.online_network.state_dict().items()},
        'target': {k: v.detach().cpu().clone() for k, v in agent.target_network.state_dict().items()},
        'replay': pickle.dumps(agent.replay.state_dict()),
        'action_rng': agent._action_rng.getstate(),
        'transition_count': agent.transition_count,
        'update_count': agent.update_count,
    }


class SpatialReuseToyTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def assert_rng_unchanged(self, snapshot):
        python_numpy, torch_before = snapshot
        after, torch_after = _global_rng_snapshot()
        self.assertEqual(after, python_numpy)
        torch.testing.assert_close(torch_after, torch_before, rtol=0, atol=0)

    def assert_agent_unchanged(self, agent, before):
        after = _agent_snapshot(agent)
        for group in ('online', 'target'):
            self.assertEqual(before[group].keys(), after[group].keys())
            for key in before[group]:
                torch.testing.assert_close(after[group][key], before[group][key], rtol=0, atol=0)
        for key in ('replay', 'action_rng', 'transition_count', 'update_count'):
            self.assertEqual(after[key], before[key])

    def test_scenario_uses_shared_mobility_demands_and_channel_38_without_side_effects(self):
        params = default_simulation_params()
        original_params = copy.deepcopy(params)
        rng = _global_rng_snapshot()
        scenario = generate_sr_scenario(params, 100, seed=37, progress=False)
        self.assert_rng_unchanged(rng)
        self.assertEqual(params, original_params)
        self.assertEqual(scenario.params, params)
        self.assertEqual((scenario.num_aps, scenario.num_stas), (3, 5))
        self.assertEqual(scenario.time_step, params['time_step'])
        self.assertEqual(scenario.bandwidth_mhz, params['ap_base_params']['bandwidth'])
        for ap in scenario.aps:
            self.assertEqual(ap.central_freq, params['channel_freqs'][38])
            self.assertTrue(ap.is_active(scenario.duration))
        self.assertEqual(len({sta.area for sta in scenario.stas}), 5)
        for sta in scenario.stas:
            self.assertEqual(sta.data_rates, [10., 30., 50.])
            self.assertEqual(sta.time_step, params['time_step'])
            self.assertEqual(sta._mobility.alpha_6, params['alpha_6'])
            self.assertIs(sta._mobility.field, scenario.mobility_field)
            self.assertEqual(sta._mobility.field.alpha_7, params['alpha_7'])
            positions = np.asarray(list(sta.trajectory.values()))
            xmin, xmax, ymin, ymax = sta.area
            self.assertTrue(np.all((positions >= [xmin, ymin]) & (positions <= [xmax, ymax])))
        self.assertTrue(set(np.unique(scenario.demands_mbps)).issubset({10., 30., 50.}))
        np.testing.assert_array_equal(
            scenario.associations,
            scenario.received_power_mw[:, :3, 3:].argmax(axis=1),
        )
        longer = generate_sr_scenario(params, 130, seed=37, progress=False)
        for name in ('received_power_mw', 'associations', 'demands_mbps', 'priorities', 'receiver_draws'):
            np.testing.assert_array_equal(getattr(scenario, name), getattr(longer, name)[:100])
        self.assert_rng_unchanged(rng)

    def test_table_iii_phy_rates_include_outage_and_bandwidth_scaling(self):
        thresholds = np.array([2., 5., 9., 11., 15., 18., 20., 25., 29.])
        expected = np.array([7.2, 14.4, 21.7, 28.9, 43.3, 57.8, 65., 72.2, 86.7])
        np.testing.assert_array_equal(sinr_to_rate_mbps(thresholds), expected)
        np.testing.assert_array_equal(sinr_to_rate_mbps(thresholds, 40.), expected * 2)
        self.assertEqual(sinr_to_rate_mbps(np.nextafter(2., -np.inf)), 0.)
        self.assertEqual(sinr_to_rate_mbps(-np.inf), 0.)
        self.assertEqual(sinr_to_rate_mbps(np.inf), 86.7)

    def test_access_checks_aggregate_power_and_protects_previously_admitted_devices(self):
        power = np.zeros((3, 3))
        power[:2, 2] = 6e-8  # Individually below -70 dBm, jointly above it.
        chosen = admissible_transmitters(power, [0, 1, 2], [-60., -60., -70.],
                                        np.ones(3, dtype=bool), [0., 1., 2.])
        np.testing.assert_array_equal(chosen, [True, True, False])
        for emitter, receiver in ((0, 1), (1, 0)):
            with self.subTest(emitter=emitter, receiver=receiver):
                power = np.zeros((2, 2))
                power[emitter, receiver] = 1e-6
                chosen = admissible_transmitters(power, [0, 1], [-70., -70.],
                                                np.ones(2, dtype=bool), [0., 1.])
                np.testing.assert_array_equal(chosen, [True, False])
        chosen = admissible_transmitters(np.zeros((3, 3)), [0, 0, 1], [-82.] * 3,
                                        np.ones(3, dtype=bool), [0., 1., 2.])
        np.testing.assert_array_equal(chosen, [True, False, True])

    def test_cca_controls_concurrent_access_and_delivered_throughput(self):
        scenario = _radio_fixture()
        conservative = SpatialReuseEnvironment(scenario, initial_cca_dbm=-82., downlink_fraction=1.)
        permissive = SpatialReuseEnvironment(scenario, initial_cca_dbm=-62., downlink_fraction=1.)
        low = conservative.advance(scenario.num_slots)
        high = permissive.advance(scenario.num_slots)
        np.testing.assert_array_equal(low['active_transmitters'].sum(axis=1), 1)
        np.testing.assert_array_equal(high['active_transmitters'].sum(axis=1), 3)
        np.testing.assert_allclose(high['network_throughputs_mbps'],
                                   3 * low['network_throughputs_mbps'])
        self.assertTrue(np.all(high['network_throughputs_mbps'] > 0))

    def test_uplink_downlink_queues_conserve_offered_bits_and_ignore_empty_cells(self):
        scenario = _radio_fixture()
        scenario.priorities[1::2] = np.r_[np.arange(3, 6), np.arange(3)]
        environment = SpatialReuseEnvironment(scenario, initial_cca_dbm=-62., downlink_fraction=.5)
        result = environment.advance(scenario.num_slots)
        unit = 1e6 * scenario.time_step
        offered = scenario.demands_mbps.sum(axis=0) * unit
        served = result['sta_throughputs_mbps'].sum(axis=0) * unit
        np.testing.assert_allclose(environment.queued_bits.sum(axis=0) + served, offered)
        np.testing.assert_allclose(result['sta_throughputs_mbps'].sum(axis=1),
                                   result['device_throughputs_mbps'].sum(axis=1))
        self.assertTrue(np.any(result['device_throughputs_mbps'][:, :3] > 0))
        self.assertTrue(np.any(result['device_throughputs_mbps'][:, 3:] > 0))
        for owners, active in zip(scenario.associations, result['active_transmitters']):
            active_owners = np.r_[np.arange(3), owners][active]
            self.assertEqual(len(active_owners), len(set(active_owners)))
        scenario.associations[:] = 0
        empty_cells = SpatialReuseEnvironment(scenario, downlink_fraction=1.).advance(scenario.num_slots)
        np.testing.assert_array_equal(empty_cells['device_throughputs_mbps'][:, 1:3], 0.)
        scenario.demands_mbps[:] = 0.
        idle_environment = SpatialReuseEnvironment(scenario)
        idle = idle_environment.advance(scenario.num_slots)
        np.testing.assert_array_equal(idle['sta_throughputs_mbps'], 0.)
        self.assertFalse(idle['active_transmitters'].any())
        np.testing.assert_array_equal(idle_environment.queued_bits, 0.)
        before = pickle.dumps(idle_environment)
        with self.assertRaisesRegex(ValueError, 'exceed'):
            idle_environment.advance(1)
        self.assertEqual(pickle.dumps(idle_environment), before)

    def test_each_ap_learns_immediately_from_the_same_selected_device(self):
        scenario = generate_sr_scenario(default_simulation_params(), 60, seed=5, progress=False)
        before = pickle.dumps(scenario)
        rng = _global_rng_snapshot()
        calls = {}
        select = InstantDQNAgent.select_action
        observe = InstantDQNAgent.observe

        def tagged_observation(environment, device):
            return np.full(environment.history_length, (device + 1) / 10., dtype=np.float32)

        def tracked_select(agent, observation, **kwargs):
            calls.setdefault(id(agent), []).append('select')
            return select(agent, observation, **kwargs)

        def tracked_observe(agent, transition):
            calls.setdefault(id(agent), []).append('observe')
            return observe(agent, transition)

        config = DQNConfig(hidden_sizes=(8,), batch_size=2, replay_capacity=32)
        with patch.object(SpatialReuseEnvironment, 'observation', tagged_observation), \
             patch.object(InstantDQNAgent, 'select_action', tracked_select), \
             patch.object(InstantDQNAgent, 'observe', tracked_observe):
            result = train_instant_learning(scenario, episodes=2, control_slots=1,
                                            history_length=4, agent_config=config, progress=False)
        self.assertEqual(pickle.dumps(scenario), before)
        self.assert_rng_unchanged(rng)
        self.assertEqual(result['episode_rewards'].shape, (2, 3))
        np.testing.assert_array_equal(result['cumulative_rewards'],
                                      np.cumsum(result['episode_rewards'], axis=0))
        self.assertLessEqual(result['training_end_slot'], training_slot_budget(2, 1, 4, 5))
        for record in result['transition_records']:
            np.testing.assert_allclose(record['state'], (record['device'] + 1) / 10.)
            np.testing.assert_array_equal(record['next_state'], record['state'])
            self.assertEqual(record['end_slot'] - record['start_slot'], 1)
            self.assertEqual(record['normalized_reward'], record['reward_mbps'] / result['reward_scale_mbps'])
            if record['device'] < scenario.num_aps:
                self.assertEqual(record['ap'], record['device'])
            else:
                self.assertEqual(record['ap'], scenario.associations[
                    record['start_slot'], record['device'] - scenario.num_aps])
        for ap, agent in enumerate(result['agents']):
            self.assertEqual(calls[id(agent)], ['select', 'observe'] * agent.transition_count)
            self.assertEqual(agent.transition_count, result['episode_decisions'][:, ap].sum())
            self.assertGreater(agent.update_count, 0)
            initial = InstantDQNAgent(agent.config)
            self.assertTrue(any(not torch.equal(value, initial.online_network.state_dict()[key])
                                for key, value in agent.online_network.state_dict().items()))

    def test_frozen_comparison_shares_future_inputs_and_does_not_train_or_mutate(self):
        scenario = generate_sr_scenario(default_simulation_params(), 70, seed=12, progress=False)
        result = train_instant_learning(
            scenario, episodes=2, control_slots=2, history_length=4,
            agent_config=DQNConfig(hidden_sizes=(8,), batch_size=2, replay_capacity=32),
            progress=False,
        )
        before_scenario, before_environment = pickle.dumps(scenario), pickle.dumps(result['environment'])
        snapshots = [_agent_snapshot(agent) for agent in result['agents']]
        rng = _global_rng_snapshot()
        with patch.object(InstantDQNAgent, 'observe', side_effect=AssertionError('Frozen inference')):
            comparison = evaluate_sr_policies(result, duration=.07, progress=False)
        self.assert_rng_unchanged(rng)
        self.assertEqual(pickle.dumps(scenario), before_scenario)
        self.assertEqual(pickle.dumps(result['environment']), before_environment)
        self.assertEqual(set(comparison), {'InstL', 'Fixed CCA'})
        start = result['training_end_slot']
        for method, evaluated in comparison.items():
            np.testing.assert_array_equal(evaluated['evaluation_times'], np.arange(start, start + 7) * .01)
            self.assertEqual(evaluated['evaluation_start_time'], result['training_end_time'])
            self.assertAlmostEqual(evaluated['evaluation_end_time'], result['training_end_time'] + .07)
            self.assertEqual(evaluated['sta_throughputs_mbps'].shape, (7, 5))
            np.testing.assert_array_equal(evaluated['required_rates_mbps'], scenario.demands_mbps[start:start + 7])
            np.testing.assert_array_equal(evaluated['associations'], scenario.associations[start:start + 7])
            np.testing.assert_array_equal(evaluated['initial_queued_bits'], result['environment'].queued_bits)
            self.assertIs(evaluated['environment'].scenario, scenario)
            np.testing.assert_allclose(evaluated['network_throughputs_mbps'],
                                       evaluated['sta_throughputs_mbps'].sum(axis=1))
            self.assertAlmostEqual(evaluated['window_mean_throughput_mbps'],
                                   evaluated['sta_throughputs_mbps'].mean())
            self.assertAlmostEqual(evaluated['window_network_throughput_mbps'],
                                   evaluated['network_throughputs_mbps'].mean())
            if method == 'Fixed CCA':
                self.assertEqual(evaluated['agents'], [])
                np.testing.assert_array_equal(evaluated['cca_history_dbm'], -82.)
            else:
                for agent, original, snapshot in zip(evaluated['agents'], result['agents'], snapshots):
                    self.assertIsNot(agent, original)
                    self.assert_agent_unchanged(agent, snapshot)
                    self.assertFalse(agent.online_network.training)
                    self.assertFalse(any(parameter.requires_grad for parameter in agent.online_network.parameters()))
        for agent, snapshot in zip(result['agents'], snapshots):
            self.assert_agent_unchanged(agent, snapshot)


if __name__ == '__main__':
    unittest.main()

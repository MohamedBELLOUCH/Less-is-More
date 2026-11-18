"""Joint scheduling, channel isolation, real updates, and frozen inference."""

import copy
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

from DQN_architecture import DQN_Subcontroller
from nodes import AP, STA
from response_timing import apply_response_timing
from wlan_parameters import joint_simulation_params
from spatial_reuse_dqn.config import DQNConfig
from spatial_reuse_dqn.network_controller import ChannelSRController
from spatial_reuse_dqn.network_environment import NetworkSREnvironment
from spatial_reuse_dqn.scheduling import add_sr_schedule, SRThresholdSchedule


def fixture():
    params = joint_simulation_params()
    params.update(controller_capacity=(2, 2), mdp_horizons={(2, 2): 3},
                  sr_mdp_horizons={ch: 3 for ch in params['channel_freqs']},
                  sr_upload_frequency=10)
    aps = [AP(i, [i * 5., 0.], [[0., 2.]], params['channel_freqs'][ch], **params['ap_base_params'])
           for i, ch in enumerate((38, 38, 46, 151, 159))]
    stas = [STA(i, 0., 2., (1., 2., 1., 2.), [10, 30, 50], .01, .9, delta=0.) for i in range(3)]
    for ap in aps:
        ap.cluster_membership_history = {0: 0 if ap.ap_id < 2 else ap.ap_id}
    times = np.arange(121) * .01
    ident = (0, 0, 0)
    agent = DQN_Subcontroller(ident, 0., float(times[-1]), [0, 1], [0, 1], len(times), episode_length=5)
    return add_sr_schedule(apply_response_timing({
        'STAs': stas, 'APs': aps, 'simulation_params': params,
        'decision_times_dict': {float(t): [ident] for t in times},
        'subcontrollers_agents': {ident: agent},
        'Clusters': {0: {0: {0: [[0, 1], [0, 1]]}}},
        'Free_STAs': {float(t): [(2, 2)] for t in times},
        'stopping_time': float(times[-1]),
    }))


class JointSpatialReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def config(self):
        return DQNConfig(architecture='DQA', hidden_sizes=(6,), batch_size=2,
                         replay_capacity=16, observation_dim=3,
                         target_update_interval=3, epsilon_decay=.1)

    def test_schedule_counts_activity_and_preserves_response_clock(self):
        scenario = fixture()
        self.assertEqual(set(scenario['sr_agents']), set(range(5)))
        np.testing.assert_allclose(np.diff(sorted(scenario['sr_decision_times_dict'])), .01)
        self.assertEqual(scenario['sr_mdp_observation_counts'], {38: 12, 46: 12, 151: 12, 159: 12})
        self.assertEqual(scenario['sr_ap_slot_observation_counts'], {38: 240, 46: 120, 151: 120, 159: 120})
        responses = [t for t, agents in scenario['decision_times_dict'].items() if agents]
        np.testing.assert_allclose(np.diff(responses), .011)
        scenario['APs'][0].activation_durations = [[0., .025], [.055, 2.]]
        add_sr_schedule(scenario)
        self.assertNotIn(0, scenario['sr_decision_times_dict'][.03])
        self.assertIn(0, scenario['sr_decision_times_dict'][.06])
        self.assertEqual(scenario['sr_mdp_observation_counts'][38], 12)
        self.assertEqual(scenario['sr_ap_slot_observation_counts'][38], 237)
        restored = pickle.loads(pickle.dumps(scenario))
        self.assertEqual(restored['sr_agents'], scenario['sr_agents'])

    def test_threshold_index_length_finiteness_and_fallback(self):
        params = joint_simulation_params()
        params['sr_mdp_horizons'] = {ch: 3 for ch in params['channel_freqs']}
        sequences = {ch: [0., 1., 2.] for ch in params['sr_mdp_horizons']}
        schedule = SRThresholdSchedule(params, sequences, {ch: 3. for ch in sequences})
        self.assertEqual([schedule.next_threshold(38) for _ in range(5)], [0., 1., 2., 3., 3.])
        self.assertEqual(schedule.event_counts[46], 0)
        for bad in ([[0.]], [0., float('inf'), 0.], [0., float('-inf'), 0.], [0., float('nan'), 0.]):
            with self.assertRaises(ValueError):
                SRThresholdSchedule(params, {**sequences, 38: bad})

    def test_finite_sr_thresholds_have_no_range_or_ordering_restriction(self):
        params = joint_simulation_params()
        params['sr_mdp_horizons'] = {ch: 2 for ch in params['channel_freqs']}
        sequences = {ch: [-100., 1e100] for ch in params['channel_freqs']}
        for fallback in (None, {ch: -50. for ch in sequences}, {ch: 1e100 for ch in sequences}):
            schedule = SRThresholdSchedule(params, sequences, fallback)
            expected = 20. if fallback is None else fallback[38]
            self.assertEqual([schedule.next_threshold(38) for _ in range(3)],
                             [-100., 1e100, expected])
        for bad in (np.inf, -np.inf, np.nan, True, '3'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SRThresholdSchedule(params, sequences, {ch: bad for ch in sequences})

    def test_complete_slot_end_is_scheduled_even_with_off_grid_coverage(self):
        scenario = fixture()
        scenario['stopping_time'] = .025
        scenario['decision_times_dict'] = {0.: [], .025: []}
        for ap in scenario['APs']:
            ap.cluster_membership_history = {0: ap.ap_id}
        add_sr_schedule(scenario)
        self.assertEqual(set(scenario['sr_decision_times_dict']), {0., .01})
        self.assertIn(.02, scenario['decision_times_dict'])
        self.assertNotIn(.02, scenario['sr_decision_times_dict'])

    def test_zero_gate_and_channel_isolated_averaging(self):
        scenario = fixture()
        sequences = {ch: [0., 2., 0.] for ch in scenario['simulation_params']['channel_freqs']}
        controller = ChannelSRController(scenario, sequences, {ch: 0. for ch in sequences},
                                         history_length=3, agent_config=self.config())
        controller.previous_active = set(controller.agents)
        for ap_id, agent in controller.agents.items():
            with torch.no_grad():
                for tensor in agent.online_network.parameters():
                    tensor.fill_(float(ap_id + 1))
            agent.update_count = 1
            controller.reward_sums[ap_id] = 0.  # Equal/worse rewards still pass zero.
            controller.reward_counts[ap_id] = 1
            controller.latest_upload_thresholds[ap_id] = 0.
        controller._federate(10, set(controller.agents))
        for ch, expected in [(38, 1.5), (46, 3.), (151, 4.), (159, 5.)]:
            for tensor in controller.global_models[ch].online_network.parameters():
                torch.testing.assert_close(tensor, torch.full_like(tensor, expected))
        self.assertEqual(controller.federation_events[0]['accepted'], (0, 1))
        # Positive threshold is a strict improvement test; no candidate passes.
        before = controller.snapshot()
        for ap_id, agent in controller.agents.items():
            agent.update_count += 1
            controller.reward_sums[ap_id], controller.reward_counts[ap_id] = 1., 1
            controller.latest_upload_thresholds[ap_id] = 2.
        controller._federate(20, set(controller.agents))
        torch.testing.assert_close(controller.snapshot(), before)
        self.assertTrue(all(not row['accepted'] for row in controller.federation_events[-4:]))

    def test_radio_uses_associations_masks_channels_and_keeps_handover_queues(self):
        scenario = fixture()
        stas, aps = scenario['STAs'], scenario['APs']
        stas[0].assign_to_ap(aps[0], 0.)
        stas[1].assign_to_ap(aps[2], 0.)
        radio = NetworkSREnvironment(scenario['simulation_params'], history_length=3)
        from spatial_reuse_dqn import network_environment
        constructor = network_environment.SpatialReuseEnvironment
        frames = []
        def capture(frame, **options):
            frames.append(frame)
            return constructor(frame, **options)
        with patch.object(network_environment, 'SpatialReuseEnvironment', side_effect=capture):
            row = radio.step(0., stas, aps, {})
        self.assertEqual(row['associations'], {0: 0, 1: 2, 2: None})
        self.assertTrue(np.all(frames[0].received_power_mw[0, 0, [2, 3, 4, 6]] == 0.))
        self.assertGreater(frames[0].received_power_mw[0, 0, 5], 0.)
        self.assertGreater(radio.queues[2].sum(), 0.)
        before = radio.queues[0].copy()
        stas[0].assign_to_ap(aps[1], .01)
        with patch.object(network_environment, 'SpatialReuseEnvironment', side_effect=capture):
            row = radio.step(.01, stas, aps, {})
        self.assertEqual(row['associations'][0], 1)
        self.assertIn(0, radio.queues)
        self.assertTrue(np.isfinite(before).all())



if __name__ == '__main__':
    unittest.main()

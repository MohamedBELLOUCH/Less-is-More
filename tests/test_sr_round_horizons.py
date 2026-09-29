"""Round-count semantics with synthetic timelines; no experiment or learning."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scenario_horizons import generate_class_limited_scenario
from spatial_reuse_dqn.scheduling import (
    add_sr_schedule, validate_sr_horizons, completed_sr_rounds, SRThresholdSchedule,
)
from spatial_reuse_dqn.network_controller import ChannelSRController


def parameters():
    return {'sr_enabled': True, 'sr_time_step': .01, 'sr_upload_frequency': 10,
            'sr_mdp_horizons': {38: 1, 46: 1}, 'channel_freqs': {38: 5.19, 46: 5.23},
            'time_step': .01, 'controller_capacity': (2, 2), 'mdp_horizons': {(2, 2): 0}}


class SRRoundHorizonTests(unittest.TestCase):
    def test_complete_round_boundaries_not_ap_count_or_partial_rounds(self):
        params = parameters()
        aps = [SimpleNamespace(ap_id=i, central_freq=5.19, cluster_membership_history={0: 0},
                               is_active=lambda t: True) for i in range(3)]
        scenario = {'simulation_params': params, 'APs': aps,
                    'decision_times_dict': {0.: [], .29: []}, 'stopping_time': .29}
        add_sr_schedule(scenario)
        self.assertEqual(scenario['sr_mdp_observation_counts'], {38: 2, 46: 2})
        self.assertEqual(scenario['sr_ap_slot_observation_counts'], {38: 87, 46: 0})
        self.assertEqual(scenario['sr_aggregation_round_times'], [.1, .2])
        for t in (0., .099, .1, .199, .2, .3):
            self.assertEqual(completed_sr_rounds(t, params), {0.: 0, .099: 0, .1: 1,
                                                            .199: 1, .2: 2, .3: 3}[t])

    def test_generator_waits_until_round_horizons_strictly_exceeded(self):
        params = parameters()
        aps = [SimpleNamespace(ap_id=i, cluster_membership_history={}) for i in range(2)]
        stas = [SimpleNamespace(sta_id=i) for i in range(2)]

        class Timeline:
            def __iter__(self):
                for t in (0., .1, .2, .3):
                    yield t, stas, aps

        timeline = Timeline()
        timeline.stas, timeline.aps = stas, aps
        with patch('scenario_horizons.NetworkTimeline', return_value=timeline), \
                patch('scenario_horizons.partitioning_APs', return_value=[aps]), \
                patch('scenario_horizons.partitioning_stas', return_value=[stas]), \
                patch('scenario_horizons.update_closest_APs'), \
                patch('scenario_horizons.architecture_classes',
                      return_value=(None, None, lambda *a, **k: SimpleNamespace())), \
                patch('scenario_horizons.apply_response_timing', side_effect=lambda scenario: scenario), \
                patch('scenario_horizons.tqdm'):
            result = generate_class_limited_scenario(params)
        self.assertEqual(result['stopping_time'], .2)
        self.assertEqual(result['sr_mdp_observation_counts'], {38: 2, 46: 2})
        self.assertEqual(result['mdp_observation_counts'], {(2, 2): 1})
        self.assertEqual(result['stopping_reason'], 'all_mdp_horizons_exceeded')

    def test_empty_round_consumes_one_threshold_per_channel(self):
        params = parameters()
        controller = object.__new__(ChannelSRController)
        controller.schedule = SRThresholdSchedule(params, {38: [123.], 46: [-7.]}, {38: 9., 46: 8.})
        controller.global_models = {38: None, 46: None}
        controller.global_scores = {38: 0., 46: 0.}
        controller.latest_upload_thresholds = {}
        controller.federation_events = []
        controller.dt = .01
        controller._federate(10, set())
        self.assertEqual(controller.schedule.event_counts, {38: 1, 46: 1})
        self.assertEqual([row['threshold'] for row in controller.federation_events], [123., -7.])
        controller._federate(20, set())
        self.assertEqual(controller.schedule.event_counts, {38: 2, 46: 2})
        self.assertEqual([row['threshold'] for row in controller.federation_events[-2:]], [9., 8.])
        self.assertTrue(all(row['accepted'] == () for row in controller.federation_events))

    def test_upload_frequency_must_be_positive_integer(self):
        for bad in (0, -1, True, 1.5, float('inf')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'sr_upload_frequency'):
                validate_sr_horizons({**parameters(), 'sr_upload_frequency': bad})


if __name__ == '__main__':
    unittest.main()

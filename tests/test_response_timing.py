"""Class clocks change inference cadence without discarding physical events."""

import copy
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from DQA_architecture import DQA_Subcontroller
from nodes import AP, STA
from response_timing import (
    RESPONSE_TIME_MODEL, apply_response_timing, class_response_time,
    is_grid_time, regular_grid_times,
)
from simulation import simulate_collaboration, simulate_max_RSSI_association


def dense_timing_scenario():
    """Two concurrent classes and a transition precisely at a response deadline."""
    physical_times = sorted({p * .01 for p in range(7)} | {.023, .033, .045})
    aps = [AP(i, [i * 2., 0.], [[0., 1.]], 5.19, 40, 20, -174, 0, 40)
           for i in range(6)]
    stas = [STA(i, 0., 1., (1., 2., 1., 2.), [10], .01, .9, delta=0)
            for i in range(6)]
    first, successor, concurrent = (0, 0, 0), (0, 0, 1), (0, 1, 0)
    membership = {
        first: ([0, 1], [0, 1]), successor: ([0, 1, 2], [0, 1]),
        concurrent: ([3, 4], [2, 3, 4]),
    }
    dense = {t: [first if t < .033 else successor, concurrent] for t in physical_times}
    agents = {}
    for identifier, (sta_ids, ap_ids) in membership.items():
        times = [t for t in physical_times if identifier in dense[t]]
        agents[identifier] = DQA_Subcontroller(
            identifier, times[0], times[-1], sta_ids, ap_ids, len(times),
            episode_length=2, omega=.4,
        )
    for ap in aps:
        ap.cluster_membership_history = {0: ap.ap_id // 2}
    aps[0].cluster_membership_history[physical_times.index(.033)] = 7
    return {
        'STAs': stas, 'APs': aps, 'subcontrollers_agents': agents,
        'decision_times_dict': dense,
        'Free_STAs': {t: [(5, 5)] for t in physical_times},
        'simulation_params': {
            'controller_capacity': (3, 3), 'time_step': .01, 'architecture': 'DQA',
            'mdp_horizons': {(n, m): 1 for n in [2, 3] for m in [2, 3]},
        },
        'Clusters': {0: {0: {0: [[0, 1], [0, 1]], 1: [[0, 1, 2], [0, 1]]},
                         1: {0: [[3, 4], [2, 3, 4]]}}},
        'mdp_observation_counts': {(2, 2): 1, (3, 2): 1, (2, 3): 1},
        'mdp_observations': [(0., (0, 0), (2, 2)), (.033, (0, 0), (3, 2))],
        'stopping_time': .06, 'generated_duration': .07,
    }


class ResponseTimingTests(unittest.TestCase):
    def test_class_response_formula_and_regular_grid(self):
        params = {'time_step': .01}
        self.assertAlmostEqual(class_response_time(params, 2, 2), .011)
        self.assertAlmostEqual(class_response_time(params, 5, 3), .07075)
        self.assertAlmostEqual(class_response_time(params, 7, 3), .55675)
        np.testing.assert_allclose(regular_grid_times(.023, .060, .01), [.03, .04, .05])
        np.testing.assert_allclose(regular_grid_times(.03, .060, .01), [.03, .04, .05])
        self.assertTrue(is_grid_time(.03, .01))
        self.assertTrue(is_grid_time(.1 + .2, .01))
        self.assertFalse(is_grid_time(.030001, .01))

    def test_resampling_preserves_physics_and_uses_independent_class_clocks(self):
        scenario = dense_timing_scenario()
        original_times = set(scenario['decision_times_dict'])
        old_observations = copy.deepcopy(scenario['mdp_observations'])
        old_counts = scenario['mdp_observation_counts'].copy()
        returned = apply_response_timing(scenario)
        self.assertIs(returned, scenario)
        self.assertEqual(scenario['response_time_model'], RESPONSE_TIME_MODEL)
        self.assertTrue(original_times.issubset(scenario['decision_times_dict']))
        self.assertEqual(scenario['mdp_observations'], old_observations)
        self.assertEqual(scenario['mdp_observation_counts'], old_counts)
        expected = {
            (0, 0, 0): [0., .011, .022],
            (0, 0, 1): [.033, .045, .057],
            (0, 1, 0): [0., .01225, .0245, .03675, .049],
        }
        for identifier, times in expected.items():
            with self.subTest(identifier=identifier):
                actual = sorted(t for t, ids in scenario['decision_times_dict'].items()
                                if identifier in ids)
                np.testing.assert_allclose(actual, times, atol=1e-14, rtol=0)
                agent = scenario['subcontrollers_agents'][identifier]
                self.assertEqual(agent.first_decision_time, actual[0])
                self.assertEqual(agent.upload_instant, actual[-1])
                self.assertEqual(agent.n_interactions, len(times))
                self.assertEqual(agent.n_episodes, len(times) // 2)
                self.assertEqual(agent.episode_length, 2)
                self.assertEqual(agent.omega, .4)
                self.assertIsInstance(agent, DQA_Subcontroller)
        self.assertEqual(scenario['decision_times_dict'][.023], [])
        self.assertNotIn((0, 0, 0), scenario['decision_times_dict'][.033])
        self.assertIn((0, 0, 1), scenario['decision_times_dict'][.033])
        self.assertEqual(max(scenario['decision_times_dict']), .06)
        self.assertAlmostEqual(scenario['response_intervals'][2, 2], .011)
        self.assertAlmostEqual(scenario['response_intervals'][2, 3], .01225)

    def test_fallback_only_on_base_grid_and_ap_partition_events_reindexed(self):
        scenario = dense_timing_scenario()
        apply_response_timing(scenario)
        for t, assignments in scenario['Free_STAs'].items():
            if is_grid_time(t, .01):
                self.assertEqual(assignments, [(5, 5)])
            else:
                self.assertEqual(assignments, [])
        merged = sorted(scenario['decision_times_dict'])
        history = scenario['APs'][0].cluster_membership_history
        self.assertEqual(history, {0: 0, merged.index(.033): 7})

    def test_last_instant_is_included_and_membership_replacement_resets_clock(self):
        scenario = dense_timing_scenario()
        old_times = sorted(scenario['decision_times_dict'])
        first, second = (0, 0, 0), (0, 0, 1)
        scenario['decision_times_dict'] = {
            t: [first if t < .023 else second]
            for t in old_times if t <= .045
        }
        scenario['stopping_time'] = .045
        scenario['subcontrollers_agents'] = {
            first: DQA_Subcontroller(first, 0., .02, [0, 1], [0, 1], 3),
            second: DQA_Subcontroller(second, .023, .045, [0, 2], [0, 1], 5),
        }
        scenario['Clusters'] = {0: {0: {0: [[0, 1], [0, 1]], 1: [[0, 2], [0, 1]]}}}
        scenario['Free_STAs'] = {t: [] for t in scenario['decision_times_dict']}
        # The saved AP history must refer to the same original physical timeline.
        for ap in scenario['APs']:
            ap.cluster_membership_history = {0: 0}
        apply_response_timing(scenario)
        successor_times = sorted(t for t, ids in scenario['decision_times_dict'].items() if second in ids)
        np.testing.assert_allclose(successor_times, [.023, .034, .045], atol=1e-14, rtol=0)
        self.assertEqual(scenario['subcontrollers_agents'][second].upload_instant, .045)
        self.assertEqual(scenario['subcontrollers_agents'][second].controlled_stas, [0, 2])

    def test_max_rssi_uses_base_ticks_but_horizon_limits_master_events(self):
        scenario = apply_response_timing(dense_timing_scenario())
        processed = sorted(scenario['decision_times_dict'])[:8]
        expected = [t for t in processed if is_grid_time(t, .01)]
        with patch('simulation.basic_association_decision') as decision:
            simulate_max_RSSI_association(scenario, horizon=8)
        self.assertEqual([call.args[2] for call in decision.call_args_list], expected)
        with patch('simulation.basic_association_decision') as decision:
            simulate_max_RSSI_association(scenario)
        np.testing.assert_allclose([call.args[2] for call in decision.call_args_list],
                                   np.arange(7) * .01)

    def test_legacy_scenario_keeps_recorded_policy_schedule(self):
        scenario = dense_timing_scenario()
        with patch('simulation.basic_association_decision') as decision:
            simulate_max_RSSI_association(scenario)
        self.assertEqual([call.args[2] for call in decision.call_args_list],
                         sorted(scenario['decision_times_dict']))

    def test_applying_timing_twice_preserves_the_existing_sparse_schedule(self):
        scenario = apply_response_timing(dense_timing_scenario())
        before = pickle.dumps(scenario)
        self.assertIs(apply_response_timing(scenario), scenario)
        self.assertEqual(pickle.dumps(scenario), before)

    def test_true_collaboration_interacts_only_at_response_instants(self):
        scenario = apply_response_timing(dense_timing_scenario())
        with patch('simulation.tqdm', side_effect=lambda values, **kwargs: values):
            result = simulate_collaboration(scenario, raw=True, return_qdb=True)
        agents = result[5]
        self.assertEqual(result[0], 3)
        self.assertEqual(result[-1].training_steps, len(scenario['decision_times_dict']))
        for identifier, agent in agents.items():
            expected = sum(identifier in ids for ids in scenario['decision_times_dict'].values())
            self.assertEqual(len(agent.rewards_history), expected)


if __name__ == '__main__':
    unittest.main()

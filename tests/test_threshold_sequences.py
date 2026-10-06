"""Threshold sequences advance by class triggering instant, not by upload."""

import copy
import unittest
from unittest.mock import patch

import numpy as np

from simulation import simulate_collaboration
from threshold_sequences import ThresholdSchedule
from test_simulations import make_scenario, XI


class ThresholdSequenceTests(unittest.TestCase):
    def test_independent_class_sequences_and_maxima(self):
        scenario = {"simulation_params": {
            "controller_capacity": (3, 2),
            "mdp_horizons": {(2, 2): 2, (3, 2): 1},
        }}
        schedule = ThresholdSchedule(
            scenario, {(2, 2): [1, 2], (3, 2): np.array([3])},
            max_thresholds={(2, 2): 20, (3, 2): 18},
        )
        self.assertEqual(schedule.next_threshold((2, 2)), 1)
        self.assertEqual(schedule.next_threshold((3, 2)), 3)
        self.assertEqual(schedule.next_threshold((3, 2)), 18)
        self.assertEqual(schedule.next_threshold((2, 2)), 2)
        self.assertEqual(schedule.next_threshold((2, 2)), 20)

    def run_approximate(self, values, maxima=None):
        scenario = make_scenario()
        scenario["simulation_params"]["mdp_horizons"][2, 2] = len(values)
        sequences = {(2, 2): values}
        original = copy.deepcopy(sequences)
        with patch("rl_common.Simulator1D") as simulator, \
             patch("simulation.tqdm", side_effect=lambda times, **kwargs: times):
            simulator.return_value.sim_path.return_value = np.array([8., 10., 12.])
            result = simulate_collaboration(
                scenario, threshold_sequences=sequences, approximate=True,
                Xi=XI, max_thresholds=maxima,
            )
        self.assertEqual(sequences, original)
        return result

    def test_simultaneous_candidates_share_entry_and_rejection_advances(self):
        result = self.run_approximate([20, 0])
        self.assertEqual(result[0], 1)  # First two rejected; later agent accepted.
        agents = result[5]
        for identifier in [(0, 0, 0), (0, 1, 0)]:
            self.assertEqual(agents[identifier].upload_threshold, 20)
            self.assertEqual(agents[identifier].upload_threshold_event, 1)
        self.assertEqual(agents[0, 0, 1].upload_threshold, 0)
        self.assertEqual(agents[0, 0, 1].upload_threshold_event, 2)

    def test_exhaustion_uses_separate_maximum_not_last_sequence_value(self):
        result = self.run_approximate([0], {(2, 2): 20})
        self.assertEqual(result[0], 2)
        self.assertEqual(result[5][0, 0, 1].upload_threshold, 20)
        zero_fallback = self.run_approximate([0], {(2, 2): 0})
        self.assertEqual(zero_fallback[5][0, 0, 1].upload_threshold, 0)
        # With mean local quality, this visit equals the existing QDB quality.
        # The strict > gate rejects equality even when the fallback is zero.
        self.assertEqual(zero_fallback[0], 2)

    def test_zero_horizon_uses_maximum_immediately(self):
        result = self.run_approximate([])
        self.assertEqual(result[0], 0)
        self.assertTrue(all(a.upload_threshold == 20 for a in result[5].values()))

    def test_schedule_restarts_for_each_simulation(self):
        first = self.run_approximate([20, 0])
        second = self.run_approximate([20, 0])
        self.assertEqual(first[:3], second[:3])

    def test_validation_rejects_bad_inputs_before_initializing_models(self):
        scenario = make_scenario()
        invalid = [
            10, {},
            {(2, 2): [1, 2], (3, 2): [1]}, {(2, 2): [np.nan, 1]},
            {(2, 2): [np.inf, 1]}, {(2, 2): [True, 1]},
            {(2, 2): "12"}, {(2, 2): [[1], [2]]},
            {(2, 2): np.array([[1, 2]])},
        ]
        for sequences in invalid:
            with self.subTest(sequences=sequences), patch("simulation.QDBMS") as db:
                with self.assertRaises((ValueError, TypeError)):
                    simulate_collaboration(scenario, threshold_sequences=sequences)
                db.assert_not_called()

    def test_maximum_validation_and_missing_horizons(self):
        scenario = make_scenario()
        for maxima in [{}, {(2, 2): np.inf}, {(2, 2): -np.inf}, {(2, 2): np.nan},
                       {(2, 2): '3'}, {(2, 2): True}]:
            with self.subTest(maxima=maxima), self.assertRaises(ValueError):
                ThresholdSchedule(scenario, {(2, 2): [0, 3]}, maxima)
        del scenario["simulation_params"]["mdp_horizons"]
        ThresholdSchedule(scenario, {(2, 2): [0, 3]})

    def test_any_finite_threshold_and_independent_fallback_are_allowed(self):
        scenario = {'simulation_params': {'controller_capacity': (2, 2),
                                         'mdp_horizons': {(2, 2): 2}}}
        for fallback in (None, {(2, 2): -50.}, {(2, 2): 1e100}):
            schedule = ThresholdSchedule(scenario, {(2, 2): [-100., 1e100]}, fallback)
            expected = 20. if fallback is None else fallback[2, 2]
            self.assertEqual([schedule.next_threshold((2, 2)) for _ in range(3)],
                             [-100., 1e100, expected])


if __name__ == "__main__":
    unittest.main()

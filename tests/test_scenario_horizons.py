"""Class horizons count cluster occurrences rather than decision instants."""

import copy
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import baselines
import baselines_approx
from nodes import AP, STA
from scenario_generation import generate_and_save_scenario
from scenario_horizons import generate_class_limited_scenario, validate_mdp_horizons
from utils import basic_association_decision, partitioning_APs, uniform_AP_placement


def parameters():
    return {
        "controller_capacity": (3, 2), "mdp_horizons": {(2, 2): 2, (3, 2): 1},
        "N_APs": 4, "time_step": 1,
        "alpha_1": 30.0, "ap_placement_sigma": 1.0,
        "area_sides": (10, 10), "alpha_6": .5, "alpha_7": 2.0,
        "mobility_field_points": 10,
        "sta_region_side_mean": 5., "sta_region_side_variance": 1.,
        "alpha_2": 5.0, "alpha_3": 5.0,
        "alpha_4": 10 / 6, "alpha_5": 5.0,
        "channel_freqs": {38: 5.19},
        "ap_base_params": dict(bandwidth=40, tx_power=20, psd_noise=-174,
                               shadowing_loss=0, breakpoint_dist=40),
        "sta_base_params": {"data_rates": [10]},
        "max_generation_steps": 1000,
    }


class ClassHorizonTests(unittest.TestCase):
    def fixture(self):
        aps = [AP(i, [i * 2, 0], [[0, 10]], 5.19, 40, 20, -174, 0, 40)
               for i in range(4)]
        stas = [STA(i, 0, 10, (1, 10, 1, 10), [10], 1, .9, delta=0)
                for i in range(6)]
        return stas, aps

    def collect(self, groups, params=None):
        params = params or parameters()
        stas, aps = self.fixture()
        class Timeline:
            def __iter__(self):
                for t, indices in enumerate(groups):
                    yield t, [stas[j] for g in indices for j in g], aps
        timeline = Timeline()
        timeline.stas, timeline.aps = stas, aps
        with patch("scenario_horizons.NetworkTimeline", return_value=timeline), \
             patch("scenario_horizons.partitioning_APs", return_value=[aps[:2], aps[2:]]), \
             patch("scenario_horizons.partitioning_stas", side_effect=[
                 [[stas[j] for j in group] for group in pair] for pair in groups
             ]):
            return generate_class_limited_scenario(params, uniform_AP_placement)

    def test_distinct_horizons_strict_counts_and_simultaneous_clusters(self):
        groups = [
            [[0, 1], [3, 4]],  # (2,2) observed twice: equality is insufficient.
            [[0, 1], [3, 4]],  # No new class observations.
            [[0, 1, 2], [3, 4]],  # (3,2) once: equality is insufficient.
            [[0, 1], [3, 4, 5]],  # Counts now 3 and 2: both exceeded.
            [[0, 1], [3, 4, 5]],  # Must never be processed.
        ]
        result = self.collect(groups)
        self.assertEqual(result["stopping_time"], 3)
        self.assertEqual(result["generated_duration"], 4)
        self.assertEqual(result["mdp_observation_counts"], {(2, 2): 3, (3, 2): 2})
        self.assertEqual(len(result["mdp_observations"]), 5)
        self.assertEqual(max(result["decision_times_dict"]), 3)

    def test_member_replacement_without_size_change_does_not_count_again(self):
        result = self.collect([
            [[0, 1], [3, 4]], [[0, 2], [3, 4]],
            [[0, 1, 2], [3, 4]], [[0, 1], [3, 4, 5]],
        ])
        self.assertEqual(result["mdp_observation_counts"][(2, 2)], 3)
        self.assertEqual(result["subcontrollers_agents"][0, 0, 1].controlled_stas, [0, 2])

    def test_unmet_horizons_abort_instead_of_returning_success(self):
        params = parameters()
        params["max_generation_steps"] = 2
        with self.assertRaisesRegex(RuntimeError, "unmet classes"):
            self.collect([[[0], [3]], [[0], [3]]], params)

    def test_single_sta_fallback_is_not_an_mdp_observation(self):
        params = parameters()
        params["controller_capacity"] = (2, 2)
        params["mdp_horizons"] = {(2, 2): 0}
        result = self.collect([[[0], [3]], [[0, 1], [3]]], params)
        self.assertEqual(result["stopping_time"], 1)
        self.assertEqual(result["mdp_observation_counts"], {(2, 2): 1})
        self.assertEqual(len(result["Free_STAs"][0]), 2)
        self.assertEqual(result["decision_times_dict"][0], [])

    def test_validation_requires_an_explicit_horizon_for_each_class(self):
        params = parameters()
        self.assertEqual(validate_mdp_horizons(params), params["mdp_horizons"])
        for bad in [{(2, 2): 2}, {(2, 2): -1, (3, 2): 2},
                    {(2, 2): 1.5, (3, 2): 2}, {(2, 2): True, (3, 2): 2}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_mdp_horizons(dict(params, mdp_horizons=bad))

    def test_max_rssi_can_choose_a_farther_ap(self):
        stas, aps = self.fixture()
        aps[0].tx_power = -100
        aps[1].tx_power = 100
        basic_association_decision([stas[0]], aps[:2], 0)
        self.assertIs(stas[0].connected_ap, aps[1])
        basic_association_decision([stas[0]], [], 1)
        self.assertIsNone(stas[0].get_current_ap(1))

    def test_partition_respects_ap_capacity_and_empty_network(self):
        _, aps = self.fixture()
        self.assertEqual(partitioning_APs([], max_aps=2), [])
        self.assertEqual(partitioning_APs(aps[:1], max_aps=2), [aps[:1]])
        groups = partitioning_APs(aps, max_aps=2)
        self.assertEqual(sorted(map(len, groups)), [2, 2])

    def test_trajectory_extension_preserves_prefix(self):
        stas, _ = self.fixture()
        sta = stas[0]
        prefix = copy.deepcopy(sta.trajectory)
        sta.extend_trajectory(20)
        for step, position in prefix.items():
            np.testing.assert_array_equal(position, sta.trajectory[step])
        self.assertEqual(sta.sojourn_period, 20)
        self.assertEqual(max(sta.trajectory), 20)

    def test_incremental_generation_save_load_and_all_simulators(self):
        np.random.seed(5)
        params = parameters()
        params["controller_capacity"] = (2, 2)
        params["mdp_horizons"] = {(2, 2): 1}
        original = copy.deepcopy(params)
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                result = generate_and_save_scenario(params)
                saved = list(Path("scenarios").glob("*.pkl"))
                self.assertEqual(len(saved), 1)
                with saved[0].open("rb") as stream:
                    loaded = pickle.load(stream)
            finally:
                os.chdir(previous)
        self.assertEqual(params, original)
        self.assertGreater(loaded["mdp_observation_counts"][2, 2], 1)
        self.assertNotIn("simulation_time_horizon", loaded["simulation_params"])
        Xi = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [.2, 0, 3, 0]])
        for module, options in [(baselines, {}), (baselines_approx, {"Xi": Xi})]:
            module.simulate_strategy_2(
                loaded, threshold_sequences={(2, 2): [20]}, **options
            )
            raw = module.simulate_raw_collaboration_scheme(loaded, **options)
            self.assertEqual(raw[0], len(loaded["subcontrollers_agents"]))
            module.simulate_max_RSSI_association(loaded)


if __name__ == "__main__":
    unittest.main()

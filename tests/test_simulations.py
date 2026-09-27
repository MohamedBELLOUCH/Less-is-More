"""Regression checks for the three retained simulation strategies."""

import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

import baselines
import baselines_approx
import selection_strategies
import selection_strategies_approx
from DQA_architecture import DQA_Subcontroller
from nodes import AP, STA
from qdb import QDBMS
from simulation import simulate_collaboration


XI = np.array([[0, 0, 0, 0], [0, 1, 0, 0],
               [0, 0, 0, 1], [.2, 0, 3, 0]])


def make_scenario(interactions=4, episode_length=2):
    aps = [AP(i, [i * 5, 0], [[0, 1000]], 5.19, 40, 20, -174, 0, 40)
           for i in range(4)]
    stas = [STA(i, 0, 1000, (1, 10, 1, 10), [10], 1, .9, delta=0)
            for i in range(4)]
    for ap in aps:
        ap.cluster_membership_history = {0: ap.ap_id // 2}
    agents, times = {}, {}
    for identifier, first, ids, ap_ids in [
        ((0, 0, 0), 0, [0, 1], [0, 1]),
        ((0, 1, 0), 0, [2, 3], [2, 3]),
        ((0, 0, 1), interactions, [0, 1], [0, 1]),
    ]:
        agents[identifier] = DQA_Subcontroller(
            identifier, first, first + interactions - 1, ids, ap_ids,
            interactions, episode_length=episode_length,
        )
        for t in range(first, first + interactions):
            times.setdefault(t, []).append(identifier)
    return {
        "STAs": stas, "APs": aps, "subcontrollers_agents": agents,
        "decision_times_dict": times, "Free_STAs": {t: [] for t in times},
        "simulation_params": {"controller_capacity": (2, 2), "mdp_horizons": {(2, 2): 2}},
        "Clusters": {0: {0: {0: [[0, 1], [0, 1]], 1: [[0, 1], [0, 1]]},
                         1: {0: [[2, 3], [2, 3]]}}},
    }


class SimulationTests(unittest.TestCase):
    def setUp(self):
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)
        self.progress = patch("simulation.tqdm", side_effect=lambda times: times)
        self.progress.start()
        self.addCleanup(self.progress.stop)

    def approximate_run(self, omega=0):
        scenario = make_scenario()
        original = pickle.dumps(scenario)
        database = QDBMS(2, 2)
        with patch("simulation.QDBMS", return_value=database), \
                patch("rl_common.Simulator1D") as simulator:
            simulator.return_value.sim_path.side_effect = [
                np.array([800., 1000., 1200.]),
                np.array([800., 1000., 1200.]),
                np.array([2000., 2400., 2600.]),
            ]
            result = simulate_collaboration(
                scenario, threshold_sequences={(2, 2): [0, 0]}, approximate=True, Xi=XI, omega=omega
            )
        self.assertEqual(pickle.dumps(scenario), original)
        return result, database

    def test_simultaneous_uploads_and_inherited_history(self):
        result, database = self.approximate_run()
        self.assertEqual(result[0], 3)
        self.assertEqual(result[2][0][0]["uploads"], 2)
        self.assertEqual(result[2][0][1]["uploads"], 1)
        self.assertEqual(result[2][0][0]["tracked_manageable_transitions"], 2)
        # Preserve the existing Strategy 2 weighting, including its first weight.
        self.assertEqual(database.QDB[2, 2][1], 8)
        self.assertAlmostEqual(database.QDB[2, 2][2], 1350)
        self.assertTrue(np.isfinite(result[1]))

    def test_omega_applies_to_committed_quality(self):
        _, database = self.approximate_run(omega=.5)
        self.assertAlmostEqual(database.QDB[2, 2][2], 1025)

    def test_threshold_rejects_and_raw_uploads_every_update(self):
        scenario = make_scenario()
        with patch("rl_common.Simulator1D") as simulator:
            simulator.return_value.sim_path.return_value = np.array([8., 10., 12.])
            selective = baselines_approx.simulate_strategy_2(scenario, {(2, 2): [20, 20]}, XI)
        raw = baselines_approx.simulate_raw_collaboration_scheme(scenario, XI)
        self.assertEqual(selective[0], 0)
        self.assertEqual(raw[0], 3)
        self.assertEqual(len(raw), 5)

    def test_raw_replaces_even_a_lower_quality_update(self):
        database = QDBMS(2, 2)
        update = database.request_model((2, 2))
        update[2] = 10
        database.upload_strategy_2((2, 2), update)
        update[2] = 5
        database.upload_strategy_2((2, 2), update)
        self.assertEqual(database.request_value_strategy2((2, 2)), 10)
        database.upload_selection_without_checking((2, 2), update)
        self.assertEqual(database.request_value_strategy2((2, 2)), 5)

    def test_horizon_and_diagnostic_return_formats(self):
        scenario = make_scenario()
        partial = baselines_approx.simulate_raw_collaboration_scheme(
            scenario, XI, horizon=4
        )
        self.assertEqual(partial[0], 2)
        empty = baselines_approx.simulate_raw_collaboration_scheme(
            scenario, XI, horizon=0
        )
        self.assertEqual(empty[0], 0)
        self.assertTrue(np.isnan(empty[1]))
        detailed = selection_strategies_approx.simulate_strategy_2(scenario, {(2, 2): [0, 0]}, XI)
        self.assertEqual(len(detailed), 8)
        self.assertEqual(len(detailed[5]), 3)
        self.assertTrue(all(len(rewards) == 2 for rewards in detailed[5].values()))
        with self.assertRaises(ValueError):
            baselines.simulate_raw_collaboration_scheme(scenario, horizon=-2)

    def test_true_simulators_train_and_preserve_scenario(self):
        scenario = make_scenario(interactions=60, episode_length=10)
        original = pickle.dumps(scenario)
        detailed = selection_strategies.simulate_strategy_2(scenario, {(2, 2): [0, 0]})
        raw = baselines.simulate_raw_collaboration_scheme(scenario)
        brief = baselines.simulate_strategy_2(scenario, {(2, 2): [20, 20]})
        self.assertEqual(len(detailed), 8)
        self.assertEqual(len(brief), 5)
        self.assertLessEqual(detailed[0], 3)
        self.assertEqual(raw[0], 3)
        for agent in detailed[5].values():
            self.assertEqual(len(agent.rewards_history), 60)
            self.assertEqual(len(agent.cumulative_rewards_history), 6)
            self.assertGreater(agent.agent.step_count, 0)
        self.assertEqual(pickle.dumps(scenario), original)

    def test_max_rssi_keeps_shared_node_references_and_final_instant(self):
        scenario = make_scenario()
        original = pickle.dumps(scenario)
        stas, aps = baselines.simulate_max_RSSI_association(scenario)
        self.assertIs(baselines.simulate_max_RSSI_association,
                      baselines_approx.simulate_max_RSSI_association)
        for sta in stas:
            expected = min(aps, key=lambda ap: np.linalg.norm(
                sta.get_position(7) - ap.position
            ))
            self.assertIs(sta.connected_ap, expected)
            self.assertEqual(sta.association_history[-1][0], 7)
        self.assertEqual(pickle.dumps(scenario), original)

    def test_no_nodes_or_no_completed_episodes(self):
        scenario = make_scenario(interactions=1, episode_length=100)
        result = baselines_approx.simulate_strategy_2(scenario, {(2, 2): [20, 20]}, XI)
        self.assertEqual(result[0], 0)
        self.assertTrue(np.isnan(result[1]))
        scenario.update(STAs=[], APs=[], subcontrollers_agents={},
                        decision_times_dict={}, Free_STAs={}, Clusters={})
        self.assertEqual(baselines.simulate_max_RSSI_association(scenario), ([], []))
        self.assertEqual(baselines.simulate_raw_collaboration_scheme(scenario)[0], 0)


if __name__ == "__main__":
    unittest.main()

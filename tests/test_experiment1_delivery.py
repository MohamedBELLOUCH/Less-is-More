"""Tiny deterministic contention replays and radar math; no training runs."""

import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from experiment_analysis.delivered_throughput import replay_delivered_throughput, normalize_radar_metrics


class Node:
    def __init__(self, identifier, position, ap=False):
        self.position = np.array(position, dtype=float)
        self.central_freq = 5.19
        self.tx_power = self.max_tx_power = 20.
        if ap:
            self.ap_id = identifier
        else:
            self.sta_id = identifier
            self.connected_ap = None
    def is_active(self, t): return True
    def get_position(self, t): return self.position.copy()


class Environment:
    def __init__(self):
        self.time_step = .01
        self.scenario_duration = .03
        self.num_stas = self.num_aps = 2
        self.aps = [Node(5, [0, 0], True), Node(8, [10, 0], True)]
        # Non-sorted identities ensure output and traffic follow environment order.
        self.stas = [Node(7, [1, 0]), Node(3, [9, 0])]
    def set_action(self, action, t):
        for i, sta in enumerate(self.stas):
            sta.connected_ap = self.aps[(action // self.num_aps**i) % self.num_aps]


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment()
        self.params = {'ap_base_params': {'bandwidth': 40., 'shadowing_loss': 0., 'psd_noise': -174.}}
        self.recorded = {'evaluation_times': np.array([0., .01, .02]),
                         'evaluation_start_time': 0., 'evaluation_end_time': .03,
                         'evaluation_actions': np.array([0, 3, 2]),
                         'evaluation_required_rates_mbps': np.array([[100., 200.]] * 3),
                         'window_mean_throughput_mbps': 123., 'mean_jain_index': .9}

    def test_queue_conservation_recorded_actions_demands_and_no_mutation(self):
        before = copy.deepcopy(self.recorded)
        rng = np.random.get_state()
        out = replay_delivered_throughput(self.env, self.recorded, self.params, progress=False)
        self.assertEqual(out['sta_ids'], (7, 3))
        np.testing.assert_array_equal(out['association_ap_ids'], [[5, 5], [8, 8], [5, 8]])
        np.testing.assert_array_equal(out['required_rates_mbps'], self.recorded['evaluation_required_rates_mbps'])
        self.assertAlmostEqual(out['total_delivered_bits'] + out['final_queued_bits'].sum(),
                               out['total_offered_bits'])
        self.assertAlmostEqual(out['mean_delivered_throughput_per_sta_mbps'],
                               out['total_delivered_bits'] / (.03 * 2 * 1e6))
        self.assertTrue(all(s.connected_ap is None for s in self.env.stas))
        for key, value in before.items():
            np.testing.assert_array_equal(self.recorded[key], value)
        np.testing.assert_array_equal(np.random.get_state()[1], rng[1])
        again = replay_delivered_throughput(self.env, self.recorded, self.params, progress=False)
        np.testing.assert_array_equal(again['sta_delivered_throughputs_mbps'], out['sta_delivered_throughputs_mbps'])

    def test_zero_offered_traffic_has_zero_delivery(self):
        self.recorded['evaluation_required_rates_mbps'][:] = 0.
        out = replay_delivered_throughput(self.env, self.recorded, self.params, progress=False)
        self.assertEqual(out['mean_delivered_throughput_per_sta_mbps'], 0.)
        self.assertEqual(out['final_queued_bits'].sum(), 0.)

    def test_rejects_incomplete_slots_bad_actions_and_bad_demands(self):
        for key, value in [('evaluation_end_time', .025), ('evaluation_actions', np.array([0., 0., 0.])),
                           ('evaluation_required_rates_mbps', np.full((3, 2), -1.))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay_delivered_throughput(self.env, dict(self.recorded, **{key: value}), self.params, progress=False)

    def test_radar_scaling_preserves_fairness_and_reverses_only_cost(self):
        values = np.array([[100., 2., 40., .8, 10.], [20., 1., 20., .9, 5.]])
        original = values.copy()
        np.testing.assert_allclose(normalize_radar_metrics(values),
                                   [[.2, 1., 1., .8, 1.], [1., .5, .5, .9, .5]])
        np.testing.assert_array_equal(values, original)
        values[:, 0] = 0.
        values[:, 1] = 0.
        scores = normalize_radar_metrics(values)
        np.testing.assert_array_equal(scores[:, 0], [1., 1.])
        np.testing.assert_array_equal(scores[:, 1], [0., 0.])
        values[1, 0] = 10.
        np.testing.assert_array_equal(normalize_radar_metrics(values)[:, 0], [1., 0.])
        values[0, 3] = np.nan
        with self.assertRaises(ValueError): normalize_radar_metrics(values)

    def test_notebook_cells_parse(self):
        nb = json.loads((Path(__file__).resolve().parents[1] /
                         'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code': ast.parse(''.join(cell['source']))


if __name__ == '__main__':
    unittest.main()

"""Hand-calculated paper metrics and plots, without training or generation."""

import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiment_analysis.paper_metrics import class_paper_metrics, model_payload_bytes


def visit(time, rewards, uploaded=False, *, pair=(5, 3), complete=True):
    return {'MDP_class': pair, 'scheduled_upload_time': time,
            'scheduled_upload_reached': complete, 'upload_gate_passed': uploaded,
            'cumulative_rewards': rewards}


def result(history):
    weights = {'critic.weight': torch.zeros(2, dtype=torch.float32),
               'proposal.weight': torch.zeros(3, dtype=torch.float64)}
    return {'target_class': (5, 3), 'threshold': 0., 'training_end_time': 3., 'training_steps': 4,
            'qdb': SimpleNamespace(QDB={(5, 3): [(weights, 1.), 0, 0., []]}),
            'history': history, 'uploads': 999}  # Intentionally ignore a network-wide counter.


class PaperMetricTests(unittest.TestCase):
    def test_event_groups_local_means_previous_min_and_best_so_far(self):
        data = result([visit(1., [2., 4.], True), visit(1., [-2., 8.], False),
                       visit(2., [4., 10.], True), visit(2., [6.], True),
                       visit(3., [10., 12.], True),
                       visit(2., [1e9], True, pair=(2, 2)),
                       visit(4., [1e9], None, complete=False)])
        before = copy.deepcopy(data['history'])
        metrics = class_paper_metrics(data)
        f2 = (np.exp(-6 / 12) + 1) / 2 + np.exp(-4 / 12)
        f3 = (np.exp(-2 / 8) + 1) / 2
        self.assertAlmostEqual(metrics['learning_performance'], f2 + f3)
        self.assertEqual(metrics['model_payload_bytes'], 32)
        self.assertEqual(metrics['local_update_bytes'], 40)
        self.assertEqual(metrics['uploaded_updates'], 4)
        self.assertEqual(metrics['total_overhead_bytes'], 160)
        self.assertEqual(metrics['objective_overhead_bytes'], 120)
        self.assertEqual(metrics['truncated_visits_excluded'], 1)
        self.assertEqual(metrics['triggering_events'], 3)
        self.assertIsNone(metrics['events'][0]['learning_performance'])
        self.assertEqual(metrics['events'][1]['previous_event_min_reward'], -2.)
        self.assertEqual(metrics['events'][2]['previous_event_min_reward'], 4.)
        self.assertEqual(metrics['contributing_visits'], 3)
        self.assertEqual(data['history'], before)
        json.dumps(metrics, allow_nan=False)

    def test_empty_previous_event_negative_rewards_and_degenerate_range(self):
        metrics = class_paper_metrics(result([visit(1., []), visit(2., [-4.]), visit(3., [-2.])]))
        self.assertEqual(metrics['events'][1]['learning_performance'], 0.)
        self.assertEqual(metrics['events'][2]['best_reward_so_far'], 0.)
        self.assertAlmostEqual(metrics['learning_performance'], np.exp(-.5))
        metrics = class_paper_metrics(result([visit(1., [5.]), visit(2., [5.])]))
        self.assertEqual(metrics['learning_performance'], 0.)
        self.assertEqual(class_paper_metrics(result([]))['learning_performance'], 0.)
        self.assertEqual(class_paper_metrics(result([]))['total_overhead_bytes'], 0)

    def test_future_rewards_do_not_change_earlier_event_performance(self):
        metrics = class_paper_metrics(result([visit(1., [0.]), visit(2., [10.]), visit(3., [100.])]))
        self.assertEqual(metrics['events'][1]['learning_performance'], 1.)
        self.assertEqual(metrics['learning_performance'], 2.)

    def test_payload_uses_actual_dtypes_and_rejects_unrecorded_outcomes(self):
        self.assertEqual(model_payload_bytes({'x': torch.zeros(3), 'y': np.zeros(4, dtype=np.float64)}), 44)
        with self.assertRaisesRegex(ValueError, 'actual upload decision'):
            class_paper_metrics(result([visit(1., [2.], None)]))
        with self.assertRaisesRegex(ValueError, 'finite one-dimensional'):
            class_paper_metrics(result([visit(1., [np.nan])]))

    def test_notebook_adds_two_figures_with_only_thresholds(self):
        nb = json.loads((Path(__file__).resolve().parents[1] /
                         'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
        cell = next(c for c in nb['cells'] if c['id'] == 'exp1-paper-metrics')
        first = result([visit(1., [0.], True), visit(2., [10.], True)])
        second = result([visit(1., [0.]), visit(2., [5.])])
        second['threshold'] = 200.
        scope = dict(pd=pd, plt=plt, display=lambda x: None,
                     training_result_1=first, training_result_2=second)
        before = set(plt.get_fignums())
        with patch.object(plt, 'show'):
            exec(compile(''.join(cell['source']), 'paper-metrics-cell', 'exec'), scope)
        figures = [plt.figure(i) for i in set(plt.get_fignums()) - before]
        self.assertEqual(len(figures), 2)
        for fig in figures:
            self.addCleanup(plt.close, fig)
            self.assertEqual(len(fig.axes[0].patches), 2)
        table = scope['paper_metrics_table']
        self.assertEqual(len(table), 2)
        self.assertEqual(table['Total uplink overhead (bytes)'].tolist(), [80, 0])
        self.assertEqual(table['Learning performance'].tolist(), [1., 1.])


if __name__ == '__main__':
    unittest.main()

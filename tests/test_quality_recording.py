"""Quality instrumentation and plot geometry, with no real training."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
import numpy as np

from qdb import QDBMS
from simulation import simulate_collaboration


class DummyDatabase(QDBMS):
    def __init__(self, *args, **kwargs):
        # Use the actual database admission methods, without creating networks.
        self.QDB = {(2, 2): [None, 0, 0., []]}


class DummyController:
    MDP_class = (2, 2)
    first_decision_time = 0.

    def __init__(self, quality, upload):
        self.quality = quality
        self.upload_instant = upload
        self.cumulative_rewards_history = [quality]

    def initialize(self, *args):
        self.local_environment = SimpleNamespace(beta=.1)

    def interact(self, t):
        pass

    def compute_associated_value_strategy_2(self, omega):
        return self.quality

    def upload_condition_strategy_2(self, global_quality, threshold, omega):
        return self.quality - global_quality > 4 * threshold

    def get_local_update(self, omega):
        return [None, 100, self.quality, []]


class QualityRecordingTests(unittest.TestCase):
    def run_stub_loop(self, record, horizon=-1):
        keys = [(0, i, 0) for i in range(3)]
        scenario = {
            'simulation_params': {'controller_capacity': (2, 2), 'mdp_horizons': {(2, 2): 2}},
            'STAs': [], 'APs': [], 'Free_STAs': {},
            'subcontrollers_agents': dict(zip(keys, [DummyController(8., 1.),
                                                      DummyController(12., 1.),
                                                      DummyController(4., 2.)])),
            'decision_times_dict': {0.: keys, 1.: keys[:2], 2.: keys[2:]},
            'Clusters': {0: {i: {0: ([0, 1], [0, 1])} for i in range(3)}},
        }
        with patch('simulation.QDBMS', DummyDatabase), \
                patch('simulation.convert_subcontroller', side_effect=lambda agent, architecture: agent), \
                patch('simulation.random.shuffle', side_effect=lambda controllers: None):
            return simulate_collaboration(scenario, threshold_sequences={(2, 2): [0., 0.]},
                                          return_qdb=True, record_quality_history=record,
                                          progress=False, horizon=horizon)

    def test_simultaneous_candidates_share_pre_quality_and_rejection_holds_global(self):
        result = self.run_stub_loop(True)
        agents, db = result[5], result[-1]
        self.assertEqual(result[0], 2)
        self.assertEqual(db.quality_history[(2, 2)], [
            {'time': 0., 'Q_QDB': 0.}, {'time': 1., 'Q_QDB': 12.}, {'time': 2., 'Q_QDB': 12.}])
        for i, quality in enumerate((8., 12.)):
            agent = agents[0, i, 0]
            self.assertEqual(agent.upload_local_quality, quality)
            self.assertEqual(agent.upload_qdb_quality_before, 0.)
            self.assertEqual(agent.upload_qdb_quality_after, 12.)
            self.assertTrue(agent.upload_gate_passed)
        rejected = agents[0, 2, 0]
        self.assertEqual(rejected.upload_local_quality, 4.)
        self.assertEqual(rejected.upload_qdb_quality_before, 12.)
        self.assertFalse(rejected.upload_gate_passed)
        plain = self.run_stub_loop(False)
        self.assertEqual(plain[0], result[0])
        self.assertEqual(plain[-1].request_value_strategy2((2, 2)), 12.)
        self.assertFalse(hasattr(plain[-1], 'quality_history'))

    def test_truncation_does_not_invent_an_upload(self):
        result = self.run_stub_loop(True, horizon=1)
        self.assertEqual(result[0], 0)
        self.assertEqual(result[-1].quality_history[(2, 2)], [{'time': 0., 'Q_QDB': 0.}])
        self.assertTrue(all(not hasattr(agent, 'upload_local_quality') for agent in result[5].values()))

    def test_notebook_plot_colours_spans_and_step_values(self):
        path = Path(__file__).resolve().parents[1] / 'Experiment 1/Experiment_1.ipynb'
        notebook = json.loads(path.read_text(encoding='utf-8'))
        cell = next(c for c in notebook['cells'] if c.get('id') == 'exp1-reward-plots')
        tree = ast.parse(''.join(cell['source']))
        definitions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
        scope = {'plt': plt, 'Line2D': Line2D}
        exec(compile(definitions, 'plot-cell', 'exec'), scope)
        result = {'threshold': 0., 'target_class': (5, 3), 'training_end_time': 5., 'history': [],
                  'qdb_quality_history': [{'time': 0., 'Q_QDB': 0.}, {'time': 3., 'Q_QDB': 8.}]}
        for i, (start, quality) in enumerate(((1., 8.), (3., 12.))):
            result['history'].append({'visit': i + 1, 'identifier': (0, i, 0),
                                      'decision_times': [start, start + 1],
                                      'running_cumulative_rewards': [quality, quality * 2],
                                      'episode_end_times': [start, start + 1],
                                      'cumulative_rewards': [quality - 1, quality + 1],
                                      'Q_local': quality})
        with patch.object(plt, 'show'):
            fig, axes = scope['plot_subcontroller_rewards'](result, 'THRESHOLD_1')
        self.addCleanup(plt.close, fig)
        for i, row in enumerate(result['history']):
            segment = axes[0].collections[i]
            np.testing.assert_allclose(segment.get_segments()[0],
                                       [[row['episode_end_times'][0], row['Q_local']],
                                        [row['episode_end_times'][-1], row['Q_local']]])
            np.testing.assert_allclose(segment.get_colors()[0], to_rgba(axes[0].lines[i].get_color()))
            self.assertIsNotNone(segment.get_linestyles()[0][1])
        global_curve = axes[0].lines[-1]
        self.assertEqual(global_curve.get_color(), 'black')
        self.assertEqual(global_curve.get_linestyle(), '-')
        self.assertEqual(global_curve.get_drawstyle(), 'steps-post')
        np.testing.assert_array_equal(global_curve.get_xdata(), [0., 3., 5.])
        np.testing.assert_array_equal(global_curve.get_ydata(), [0., 8., 8.])


if __name__ == '__main__':
    unittest.main()

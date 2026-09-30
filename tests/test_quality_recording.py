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
from DQA_architecture import DQA_Subcontroller
from DQN_architecture import DQN_Subcontroller
from AQL_architecture import AQL_Subcontroller


class LocalQualityTests(unittest.TestCase):
    def test_local_mean_drives_quality_gate_and_uploaded_score_for_all_architectures(self):
        for controller_class in (DQA_Subcontroller, DQN_Subcontroller, AQL_Subcontroller):
            with self.subTest(architecture=controller_class.__name__):
                # Exercise production methods without creating or training networks.
                controller = controller_class.__new__(controller_class)
                controller.episode_length = 2
                controller.local_environment = SimpleNamespace(num_stas=5, num_aps=3)
                controller.agent = SimpleNamespace(get_parameters=lambda: {}, epsilon=0.)
                controller.cumulative_rewards_history = [6., 18., -3.]
                controller.current_episode_rewards = [1000.]
                controller.rewards_history = [3., 3., 9., 9., -1., -2., 1000.]
                for inherited in ([0, 0.], [100, 9999.]):
                    controller.associated_values = inherited
                    for omega in (0., .5, 1.):
                        self.assertEqual(controller.compute_associated_value_strategy_2(omega), 7.)
                        self.assertEqual(controller.get_local_update(omega)[2], 7.)
                        self.assertFalse(controller.upload_condition_strategy_2(7., 0., omega))
                        self.assertTrue(controller.upload_condition_strategy_2(6., 0., omega))
                        self.assertFalse(controller.upload_condition_strategy_2(6., 1., omega))
                        self.assertTrue(controller.upload_condition_strategy_2(6., .5, omega))
                controller.cumulative_rewards_history = [6.]
                controller.associated_values = [0, 0.]
                self.assertEqual(controller.compute_associated_value_strategy_2(0.), 6.)
                controller.cumulative_rewards_history = []
                self.assertEqual(controller.compute_associated_value_strategy_2(), 0.)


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
        return self.quality - global_quality > threshold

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
        definitions = ast.Module(body=[n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[])
        scope = {'plt': plt, 'Line2D': Line2D}
        exec(compile(definitions, 'plot-cell', 'exec'), scope)
        result = {'threshold': 0., 'target_class': (5, 3), 'training_end_time': 5., 'history': [],
                  'qdb_quality_history': [{'time': 0., 'Q_QDB': 0.}, {'time': 3., 'Q_QDB': 8.}]}
        # First upload coincides with its own global update (old plot made it red).
        # Last visit has high quality but no upload opportunity before truncation.
        for i, (start, quality, uploaded) in enumerate(((2., 8., True), (3., 8., False),
                                                      (4., 20., None))):
            result['history'].append({'visit': i + 1, 'identifier': (0, i, 0),
                                      'decision_times': [start, start + 1],
                                      'running_cumulative_rewards': [quality, quality * 2],
                                      'episode_end_times': [start, start + 1],
                                      'cumulative_rewards': [quality - 1, quality + 1],
                                      'Q_local': quality, 'upload_gate_passed': uploaded})
        with patch.object(plt, 'show'):
            fig, ax = scope['plot_subcontroller_rewards'](result, 'THRESHOLD_1')
        self.addCleanup(plt.close, fig)
        for i, row in enumerate(result['history']):
            bar = ax.patches[i]
            self.assertEqual(bar.get_x(), row['episode_end_times'][0])
            self.assertEqual(bar.get_width(), row['episode_end_times'][-1] - row['episode_end_times'][0])
            self.assertEqual(bar.get_height(), row['Q_local'])
            expected_color = '#2E8B57' if row['upload_gate_passed'] else '#C0392B'
            np.testing.assert_allclose(bar.get_facecolor(), to_rgba(expected_color, alpha=.5))
        global_curve = ax.lines[-1]
        self.assertEqual(global_curve.get_color(), 'black')
        self.assertEqual(global_curve.get_linestyle(), '-')
        self.assertEqual(global_curve.get_drawstyle(), 'steps-post')
        np.testing.assert_array_equal(global_curve.get_xdata(), [0., 3., 5.])
        np.testing.assert_array_equal(global_curve.get_ydata(), [0., 8., 8.])


if __name__ == '__main__':
    unittest.main()

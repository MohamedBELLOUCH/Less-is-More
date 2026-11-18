"""SR demo fairness checks on synthetic rates; no simulation or learning."""

import ast
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('sr_demo_fairness',
    ROOT / 'SR_demo/spatial_reuse_dqn/fairness.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
jain = MODULE.jain_throughput_index


class SRDemoFairnessTests(unittest.TestCase):
    def test_equal_unequal_starved_and_zero_service(self):
        self.assertEqual(jain([5., 5., 5.]), 1.)
        self.assertAlmostEqual(jain([10., 0., 0., 0., 0.]), .2)
        self.assertAlmostEqual(jain([3., 1.]), .8)
        self.assertTrue(np.isnan(jain([0., 0.])))
        self.assertEqual(jain([1.]), 1.)

    def test_invalid_inputs_and_scale_invariance(self):
        for bad in ([], [[1., 2.]], [np.nan], [np.inf], [-1., 2.], ['1', '2'], [True]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                jain(bad)
        for scale in (1e-200, 1., 1e200):
            self.assertAlmostEqual(jain(np.array([1., 3.]) * scale), .8)

    def test_embedded_modules_match_reusable_files_and_notebook_parses(self):
        nb = json.loads((ROOT / 'SR_demo/SR_toy_experiments.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            if source.startswith('%%sr_module '):
                header, source = source.split('\n', 1)
                if cell['id'] in ('sr-source-fairness', 'sr-source-13'):
                    filename = header.split()[1].replace('.', '/') + '.py'
                    self.assertEqual(source.strip(), (ROOT / 'SR_demo' / filename).read_text().strip())
            ast.parse(source)

    def test_notebook_uses_window_throughputs_and_renders_four_methods(self):
        nb = json.loads((ROOT / 'SR_demo/SR_toy_experiments.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: ''.join(c['source']) for c in nb['cells']}
        names = ['Max-RSSI (fixed CCA)', 'InstL (no federation)', 'InstL (Q=100)', 'InstL (Q=500)']
        rates = [np.array([[10., 0.], [0., 10.]]), np.array([[10., 0.], [10., 0.]]),
                 np.array([[3., 1.], [3., 1.]]), np.zeros((2, 2))]
        comparison = {name: {'sta_throughputs_mbps': rate.copy(), 'evaluation_start_time': 5.,
                             'evaluation_end_time': 5.02} for name, rate in zip(names, rates)}
        scope = dict(np=np, pd=pd, plt=plt, display=lambda x: None, comparison=comparison,
                     throughput_summary=pd.DataFrame(index=names), jain_throughput_index=jain,
                     method_colors=dict(zip(names, ['gray', 'blue', 'orange', 'green'])))
        tree = ast.parse(cells['sr-fairness-summary'])
        tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)]
        exec(compile(tree, 'summary', 'exec'), scope)
        np.testing.assert_allclose(scope['fairness_summary']['Jain throughput fairness'],
                                   [1., .5, .8, np.nan], equal_nan=True)
        self.assertEqual(scope['fairness_summary'].iloc[0]['Start (s)'], 5.)
        for name, original in zip(names, rates):
            np.testing.assert_array_equal(comparison[name]['sta_throughputs_mbps'], original)
        # A time-sharing network is fair over the window despite unfair individual slots.
        self.assertEqual(jain(rates[0][0]), .5)
        with patch.object(plt, 'show'):
            exec(compile(cells['sr-fairness-plot'], 'plot', 'exec'), scope)
        self.addCleanup(plt.close, scope['fig'])
        ax = scope['ax']
        self.assertEqual(len(ax.get_xticklabels()), 4)
        self.assertEqual(len(ax.patches), 3)  # No misleading zero-valued bar for NaN.
        self.assertTrue(any('N/A' in label.get_text() for label in ax.texts))


if __name__ == '__main__':
    unittest.main()

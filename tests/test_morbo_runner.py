"""MORBO signs, sequence-domain wiring and an inexpensive synthetic BO run."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model_calibration.morbo_runner import run_morbo, synthetic_objective
from model_calibration.threshold_space import ThresholdSpace, hypervolume_2d_minimize


ROOT = Path(__file__).resolve().parents[1]


class MORBOTests(unittest.TestCase):
    def test_real_optimizer_ten_steps_and_fixed_reference_archive(self):
        horizons = {(3, 3): 2, (5, 3): 0, '38': 2}
        objective, reference = synthetic_objective(horizons)
        calls = []
        def evaluate(sequences):
            self.assertEqual(set(sequences), set(horizons))
            self.assertEqual(len(sequences[(5, 3)]), 0)
            pair = objective(sequences)
            self.assertLess(pair[1], 0.)
            calls.append(pair)
            return pair
        py_state, np_state = random.getstate(), np.random.get_state()
        torch_state, threads = torch.get_rng_state().clone(), torch.get_num_threads()
        result = run_morbo(evaluate, horizons, steps=10, n_initial=8, raw_samples=32,
                          fit_maxiter=10, reference_point=reference, progress=False)
        self.assertEqual(result['steps'], 10)
        self.assertEqual([row['step'] for row in result['history']], list(range(11)))
        self.assertEqual(len(calls), result['history'][-1]['n_evaluations'])
        self.assertGreaterEqual(len(calls), 18)
        np.testing.assert_array_equal(result['Y'], calls)  # Public signs never change.
        for row in result['history']:
            self.assertAlmostEqual(row['hypervolume'], hypervolume_2d_minimize(
                result['Y'][:row['n_evaluations']], reference))
        self.assertTrue(np.all(np.diff([row['hypervolume'] for row in result['history']]) >= -1e-12))
        space = ThresholdSpace(horizons)
        for vector, sequences in zip(result['pareto_X'], result['pareto_threshold_sequences']):
            np.testing.assert_array_equal(space.flatten(sequences), vector)
        self.assertEqual(random.getstate(), py_state)
        np.testing.assert_equal(np.random.get_state(), np_state)
        torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)
        self.assertEqual(torch.get_num_threads(), threads)

    def test_boundary_negates_both_objectives_and_restart_budget_is_recorded(self):
        from third_party.morbo.state import TRBOState
        original_update = TRBOState.update
        original_tr_update = TRBOState.update_trust_regions_and_log
        maximization_outcomes = []
        updates = []
        def update(instance, X, Y, new_ind, **kwargs):
            maximization_outcomes.extend(Y.detach().numpy().copy())
            return original_update(instance, X=X, Y=Y, new_ind=new_ind, **kwargs)
        def regions(instance, **kwargs):
            actual = original_tr_update(instance, **kwargs)
            updates.append(1)
            return [True, False] if len(updates) == 1 else actual
        objective, reference = synthetic_objective({(3, 3): 2})
        with patch.object(TRBOState, 'update', update), \
                patch.object(TRBOState, 'update_trust_regions_and_log', regions):
            result = run_morbo(objective, {(3, 3): 2}, steps=2, n_initial=4,
                              raw_samples=16, fit_maxiter=5, reference_point=reference, progress=False)
        np.testing.assert_array_equal(maximization_outcomes, -result['Y'])
        self.assertEqual(result['history'][1]['restarted_regions'], [0])
        self.assertEqual(result['history'][-1]['n_evaluations'], 7)  # 4 + 2 acquisitions + restart.

    def test_notebook_factory_recreates_ensemble_and_dispatches_expected_objective(self):
        nb = json.loads((ROOT / 'Experiment 6/Model_based_heuristic.ipynb').read_text(encoding='utf-8'))
        cells = {cell['id']: ''.join(cell['source']) for cell in nb['cells']}
        self.assertIn('## MORBO', cells['morbo-section'])
        scope = {}
        exec(compile(cells['morbo-wlan-function'], 'morbo-wlan-function', 'exec'), scope)
        self.assertFalse(scope['RUN_WLAN_MORBO'])
        horizons, matrices = {(3, 3): 2}, {(3, 3): np.zeros((4, 4))}
        scope['horizon_medians'] = horizons
        samples, seen = [object(), object()], []
        def expected(ensemble, thresholds, xi):
            self.assertIs(xi, matrices)
            self.assertEqual(list(ensemble), samples)
            seen.append(thresholds)
            return (10., -2.)
        def optimizer(objective, actual_horizons, **kwargs):
            self.assertIs(actual_horizons, horizons)
            self.assertEqual(kwargs['steps'], 10)
            for candidate in ({(3, 3): [0., 1.]}, {(3, 3): [.5, .5]}):
                self.assertEqual(objective(candidate), (10., -2.))
            return 'optimized'
        scope.update(expected_F_surrogate=expected, run_morbo=optimizer)
        self.assertEqual(scope['optimize_threshold_sequences'](lambda: iter(samples), matrices), 'optimized')
        self.assertEqual(len(seen), 2)
        with self.assertRaisesRegex(ValueError, 'reusable collection'):
            scope['optimize_threshold_sequences'](iter(samples), matrices)

    def test_plot_has_one_unmodified_curve_and_records_evaluation_archive(self):
        import matplotlib
        matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt
        import pandas as pd
        nb = json.loads((ROOT / 'Experiment 6/Model_based_heuristic.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: ''.join(c['source']) for c in nb['cells']}
        points = np.array([[2., -1.], [1., -2.]])
        result = dict(algorithm='MORBO test fixture', reference_point=np.array([3., 0.]),
                      history=[dict(step=0, hypervolume=1., n_evaluations=1),
                               dict(step=1, hypervolume=4., n_evaluations=2)],
                      X=np.zeros((2, 2)), Y=points)
        with tempfile.TemporaryDirectory() as tmp:
            scope = dict(plt=plt, json=json, EXPERIMENT_DIR=Path(tmp), MORBO_STEPS=1,
                         MORBO_SEED=42, SYNTHETIC_HORIZONS={(3, 3): 2}, morbo_synthetic_result=result,
                         hypervolume_history=pd.DataFrame(result['history']))
            with patch.object(plt, 'show'), redirect_stdout(io.StringIO()):
                exec(compile(cells['morbo-hypervolume-plot'], 'plot', 'exec'), scope)
            self.addCleanup(plt.close, scope['fig'])
            self.assertEqual(len(scope['ax'].lines), 1)
            np.testing.assert_array_equal(scope['ax'].lines[0].get_ydata(), [1., 4.])
            saved = json.loads((scope['MORBO_RESULTS_DIR'] / 'result.json').read_text(encoding='utf-8'))
            np.testing.assert_array_equal(saved['Y_minimization'], points)


if __name__ == '__main__':
    unittest.main()

"""qNParEGO's actual acquisition, minimization signs, and archive accounting."""

from contextlib import ExitStack
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model_calibration.morbo_runner import synthetic_objective
from model_calibration import qnparego_runner
from model_calibration.threshold_space import ThresholdSpace, hypervolume_2d_minimize

ROOT = Path(__file__).resolve().parents[1]


class QNParEGOTests(unittest.TestCase):
    def test_notebook_uses_same_problem_and_recreates_ensemble_for_every_candidate(self):
        notebook = json.loads((ROOT / 'Experiment 6/Model_based_heuristic.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: ''.join(c['source']) for c in notebook['cells']}
        self.assertIn('## qNParEGO', cells['qnparego-section'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
        scope = {}
        exec(compile(cells['qnparego-wlan-function'], 'qnparego-wlan-function', 'exec'), scope)
        self.assertFalse(scope['RUN_WLAN_QNPAREGO'])
        horizons, matrices, samples = {(3, 3): 2}, {(3, 3): np.zeros((4, 4))}, [object(), object()]
        seen = []
        def expected(ensemble, thresholds, xi):
            self.assertEqual(list(ensemble), samples)
            self.assertIs(xi, matrices)
            seen.append(thresholds)
            return (5., -3.)
        def optimizer(objective, actual_horizons, **kwargs):
            self.assertIs(actual_horizons, horizons)
            self.assertEqual(kwargs['steps'], 10)
            for sequence in ([0., 1.], [.5, .5]):
                self.assertEqual(objective({(3, 3): sequence}), (5., -3.))
            return 'done'
        scope.update(expected_F_surrogate=expected, run_qnparego=optimizer, horizon_medians=horizons)
        self.assertEqual(scope['optimize_threshold_sequences_qnparego'](lambda: iter(samples), matrices), 'done')
        self.assertEqual(len(seen), 2)
        with self.assertRaisesRegex(ValueError, 'reusable collection'):
            scope['optimize_threshold_sequences_qnparego'](iter(samples), matrices)

    def test_notebook_saves_one_curve_without_changing_measured_hypervolume(self):
        import matplotlib
        matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt
        import pandas as pd
        notebook = json.loads((ROOT / 'Experiment 6/Model_based_heuristic.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: ''.join(c['source']) for c in notebook['cells']}
        result = dict(algorithm='qNParEGO test fixture', reference_point=np.array([3., 0.]),
                      history=[dict(step=0, n_evaluations=1, hypervolume=1.),
                               dict(step=1, n_evaluations=2, hypervolume=2.)],
                      X=np.zeros((2, 2)), Y=np.array([[2., -1.], [1., -1.]]),
                      scalarization_weights=np.array([[[.25, .75]]]))
        with tempfile.TemporaryDirectory() as tmp:
            scope = dict(plt=plt, json=json, EXPERIMENT_DIR=Path(tmp), QNPAREGO_STEPS=1,
                         QNPAREGO_SEED=42, QNPAREGO_SYNTHETIC_HORIZONS={(3, 3): 2},
                         qnparego_synthetic_result=result,
                         qnparego_hypervolume_history=pd.DataFrame(result['history']))
            with patch.object(plt, 'show'):
                exec(compile(cells['qnparego-hypervolume-plot'], 'plot', 'exec'), scope)
            self.addCleanup(plt.close, scope['qnparego_fig'])
            self.assertEqual(len(scope['qnparego_ax'].lines), 1)
            np.testing.assert_array_equal(scope['qnparego_ax'].lines[0].get_ydata(), [1., 2.])
            saved = json.loads((scope['QNPAREGO_RESULTS_DIR'] / 'result.json').read_text(encoding='utf-8'))
            np.testing.assert_array_equal(saved['Y_minimization'], result['Y'])
            np.testing.assert_array_equal(saved['scalarization_weights'], result['scalarization_weights'])

    def test_real_batched_qnei_optimizer_preserves_public_signs_archive_and_rng(self):
        from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
        from botorch.acquisition.objective import GenericMCObjective
        from botorch.models import SingleTaskGP
        from botorch.optim.optimize import optimize_acqf_list

        horizons = {(3, 3): 2, (5, 3): 0, '38': 2}
        space = ThresholdSpace(horizons)
        objective, reference = synthetic_objective(horizons)
        calls, gp_targets, acquisitions, batches = [], [], [], []

        def evaluate(sequences):
            self.assertEqual(set(sequences), set(horizons))
            self.assertEqual(len(sequences[(5, 3)]), 0)
            self.assertTrue(np.all((space.flatten(sequences) >= 0)
                                   & (space.flatten(sequences) <= 1)))
            pair = objective(sequences)
            self.assertLess(pair[1], 0.)
            calls.append(pair)
            return pair

        original_gp_init = SingleTaskGP.__init__
        original_qnei_init = qNoisyExpectedImprovement.__init__

        def gp_init(instance, *args, **kwargs):
            targets = kwargs['train_Y'] if 'train_Y' in kwargs else args[1]
            gp_targets.append(targets.detach().cpu().numpy().copy())
            return original_gp_init(instance, *args, **kwargs)

        def qnei_init(instance, *args, **kwargs):
            original_qnei_init(instance, *args, **kwargs)
            self.assertIs(type(instance), qNoisyExpectedImprovement)
            self.assertIsInstance(instance.objective, GenericMCObjective)
            acquisitions.append(instance)

        def optimize_list(*args, **kwargs):
            acqfs = kwargs.get('acq_function_list', args[0] if args else None)
            batches.append(list(acqfs))
            return optimize_acqf_list(*args, **kwargs)

        list_patch = ('model_calibration.qnparego_runner.optimize_acqf_list'
                      if hasattr(qnparego_runner, 'optimize_acqf_list')
                      else 'botorch.optim.optimize.optimize_acqf_list')
        py_state, np_state = random.getstate(), np.random.get_state()
        torch_state, threads = torch.get_rng_state().clone(), torch.get_num_threads()
        with ExitStack() as stack:
            stack.enter_context(patch.object(SingleTaskGP, '__init__', gp_init))
            stack.enter_context(patch.object(qNoisyExpectedImprovement, '__init__', qnei_init))
            stack.enter_context(patch(list_patch, optimize_list))
            result = qnparego_runner.run_qnparego(
                evaluate, horizons, steps=2, n_initial=6, batch_size=2,
                num_restarts=2, raw_samples=16, mc_samples=16,
                fit_maxiter=8, acq_maxiter=15, reference_point=reference,
                seed=42, progress=False)

        # The algorithm must use qNEI under an independently sampled scalarization
        # for each batch member, with BoTorch's sequential-pending optimizer.
        self.assertEqual(len(acquisitions), 4)
        self.assertEqual([len(batch) for batch in batches], [2, 2])
        self.assertEqual(batches, [acquisitions[:2], acquisitions[2:]])
        weights = np.asarray(result['scalarization_weights'])
        self.assertEqual(weights.shape, (2, 2, 2))
        self.assertTrue(np.all(weights > 0))
        np.testing.assert_allclose(weights.sum(axis=-1), 1.)
        self.assertFalse(np.allclose(weights[0, 0], weights[0, 1]))
        self.assertFalse(np.allclose(weights[0], weights[1]))

        self.assertEqual(result['steps'], 2)
        self.assertIn('qNParEGO', result['algorithm'])
        self.assertEqual([row['step'] for row in result['history']], [0, 1, 2])
        self.assertEqual([row['n_evaluations'] for row in result['history']], [6, 8, 10])
        self.assertEqual(len(calls), 10)
        self.assertEqual(result['X'].shape, (10, 4))
        np.testing.assert_array_equal(result['Y'], calls)
        # Public objectives are minimized; the GP alone sees their negatives.
        self.assertEqual([len(targets) for targets in gp_targets], [6, 8])
        for targets in gp_targets:
            np.testing.assert_array_equal(targets, -result['Y'][:len(targets)])
        np.testing.assert_array_equal(result['reference_point'], reference)
        for row in result['history']:
            self.assertAlmostEqual(row['hypervolume'], hypervolume_2d_minimize(
                result['Y'][:row['n_evaluations']], reference))
        self.assertTrue(np.all(np.diff([row['hypervolume'] for row in result['history']]) >= -1e-12))
        for vector, sequences in zip(result['pareto_X'], result['pareto_threshold_sequences']):
            np.testing.assert_array_equal(space.flatten(sequences), vector)
        self.assertEqual(random.getstate(), py_state)
        np.testing.assert_equal(np.random.get_state(), np_state)
        torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)
        self.assertEqual(torch.get_num_threads(), threads)

    def test_invalid_parameters_rejected_before_objective_evaluation(self):
        def must_not_evaluate(_):
            self.fail('Invalid optimizer settings must fail before evaluations')

        for kwargs in ({'steps': 0}, {'steps': True}, {'n_initial': 1},
                       {'batch_size': 0}, {'num_restarts': 0}, {'mc_samples': 0},
                       {'raw_samples': 0}, {'fit_maxiter': 0}, {'acq_maxiter': 0},
                       {'cpu_threads': 0}, {'seed': -1}, {'seed': 2**32},
                       {'reference_point': [np.nan, 0.]}, {'reference_point': [1.]}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                qnparego_runner.run_qnparego(must_not_evaluate, {(3, 3): 2}, **kwargs)

    def test_invalid_objective_rejected_and_rng_restored(self):
        before_py, before_np = random.getstate(), np.random.get_state()
        before_torch, threads = torch.get_rng_state().clone(), torch.get_num_threads()
        with self.assertRaisesRegex(ValueError, 'finite'):
            qnparego_runner.run_qnparego(lambda _: (1., np.nan), {(3, 3): 2},
                                        steps=1, n_initial=2, progress=False)
        self.assertEqual(random.getstate(), before_py)
        np.testing.assert_equal(np.random.get_state(), before_np)
        torch.testing.assert_close(torch.get_rng_state(), before_torch, rtol=0, atol=0)
        self.assertEqual(torch.get_num_threads(), threads)


if __name__ == '__main__':
    unittest.main()

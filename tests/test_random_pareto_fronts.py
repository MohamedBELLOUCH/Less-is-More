"""Front definitions, minimization signs and interrupted sampling, without WLAN runs."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiment_analysis.random_pareto_fronts import collect_realizations, compute_fronts


class RandomFrontTests(unittest.TestCase):
    def test_numerical_failures_are_saved_skipped_and_resume_without_retry(self):
        sequences = np.array([[0., 0.], [.5, .5], [1., 1.]])
        calls = []
        def evaluate(seq, *, seed):
            calls.append(seed)
            if seq[0] == 0.:
                raise FloatingPointError('overflow encountered in exp')
            if seq[0] == .5:
                return [np.inf, 3.]
            return [2., 3.]
        with tempfile.TemporaryDirectory() as directory:
            result = collect_realizations(evaluate, sequences, repetitions=2,
                                          cache_directory=directory, progress=False)
            self.assertEqual(len(calls), 6)
            self.assertEqual(len(result['failures']), 4)
            self.assertTrue(np.isnan(result['samples'][:2]).all())
            np.testing.assert_array_equal(result['complete_sequences'], [False, False, True])
            again = collect_realizations(evaluate, sequences, repetitions=2,
                                         cache_directory=directory, progress=False)
            self.assertEqual(len(calls), 6)
            self.assertEqual(again['failures'], result['failures'])
            with np.load(result['cache_path'], allow_pickle=False) as saved:
                self.assertIn('overflow encountered in exp', str(saved['failures_json']))

    def test_bad_configuration_is_not_silently_skipped(self):
        def evaluate(seq, *, seed):
            raise ValueError('wrong Xi shape')
        with self.assertRaisesRegex(ValueError, 'wrong Xi shape'):
            collect_realizations(evaluate, [[0.]], progress=False)

    def test_fronts_exclude_incomplete_sequences_and_handle_all_failed(self):
        good = np.array([[[2., 8.], [4., 6.]], [[8., 2.], [7., 3.]]])
        bad = np.array([[[np.nan, np.nan], [1e6, 1e6]]])
        result = compute_fronts(np.concatenate((good, bad)), n_points=3)
        expected = compute_fronts(good, n_points=3)
        for key in ('expected_front', 'rts_front', 'reference_point', 'mean_objectives'):
            np.testing.assert_array_equal(result[key], expected[key])
        np.testing.assert_array_equal(result['excluded_sequence_indices'], [2])
        self.assertEqual(result['failed_realizations'], 1)
        empty = compute_fronts(bad)
        self.assertFalse(empty['available'])
        self.assertIsNone(empty['reference_point'])
        self.assertEqual(empty['expected_front'].shape, (0, 2))

    def test_source_grouping_and_rts_mean_before_scalarization(self):
        # Unequal sequence/realization counts expose accidental transposition.
        values = np.array([[[2.,8.], [4.,6.], [6.,4.]],
                           [[8.,2.], [7.,3.], [3.,7.]]])
        result = compute_fronts(values, reference_point=[10.,10.], n_points=3)
        np.testing.assert_allclose(result['expected_front'][1], [6.5,6.5])
        np.testing.assert_allclose(result['rts_front'][1], [6.,6.])
        np.testing.assert_allclose(result['mean_objectives'], [[4.,6.],[6.,4.]])
        self.assertNotIn('str_front', result)

    def test_minimization_reference_handles_negative_performance_and_axis_units(self):
        values = np.array([[[10.,-8.], [20.,-6.]], [[30.,-9.], [12.,-3.]]])
        result = compute_fronts(values, reference_padding_fraction=.05)
        np.testing.assert_allclose(result['empirical_nadir'], [30.,-3.])
        np.testing.assert_allclose(result['reference_point'], [31.,-2.7])
        scale, shift = np.array([1000.,.1]), np.array([7.,-11.])
        transformed = compute_fronts(values*scale+shift)
        for name in ('expected_front', 'rts_front', 'reference_point'):
            np.testing.assert_allclose(transformed[name], result[name]*scale+shift)
            self.assertTrue(np.all(result[name] <= result['reference_point'] + 1e-10))

    def test_constant_objective_axes_do_not_crash_or_fabricate_variation(self):
        zero = compute_fronts(np.zeros((5,10,2)))
        self.assertTrue(zero['all_realizations_identical'])
        for key in ('expected_front', 'rts_front'):
            np.testing.assert_array_equal(zero[key], np.zeros((200,2)))
        values = np.array([[[5.,-2.],[5.,-4.]], [[5.,-6.],[5.,-2.]]])
        result = compute_fronts(values)
        np.testing.assert_allclose(result['expected_front'], np.tile([5.,-5.],(200,1)))
        np.testing.assert_allclose(result['rts_front'], np.tile([5.,-4.],(200,1)))

    def test_resume_reuses_completed_draws_and_retains_inputs(self):
        sequences = np.array([[0.,1.],[.25,.75],[.5,.5]])
        calls = []
        def evaluate(seq, *, seed):
            calls.append(seed)
            if len(calls) == 4:
                raise RuntimeError('interrupt synthetic batch')
            return (sum(seq), np.random.default_rng(seed).normal())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'interrupt'):
                collect_realizations(evaluate, sequences, repetitions=2, seed=42,
                                     cache_directory=directory, context={'Xi':'test'}, progress=False)
            resumed_calls=[]
            def resumed(seq, *, seed):
                resumed_calls.append(seed)
                return (sum(seq), np.random.default_rng(seed).normal())
            result=collect_realizations(resumed, sequences, repetitions=2, seed=42,
                                       cache_directory=directory, context={'Xi':'test'}, progress=False)
            self.assertEqual(result['cached_evaluations'],3)
            self.assertEqual(len(resumed_calls),3)
            self.assertEqual(len(np.unique(result['seeds'])),6)
            with np.load(result['cache_path'], allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['sequences'],sequences)
                self.assertIn('test',str(saved['context_json']))
            calls_before=len(resumed_calls)
            again=collect_realizations(resumed, sequences, repetitions=2, seed=42,
                                     cache_directory=directory, context={'Xi':'test'}, progress=False)
            self.assertEqual(len(resumed_calls),calls_before)
            np.testing.assert_array_equal(again['samples'],result['samples'])
            changed=collect_realizations(resumed, sequences, repetitions=2, seed=42,
                                         cache_directory=directory, context={'Xi':'new'}, progress=False)
            self.assertEqual(changed['cached_evaluations'],0)
            self.assertNotEqual(changed['cache_path'],result['cache_path'])


if __name__ == '__main__':
    unittest.main()

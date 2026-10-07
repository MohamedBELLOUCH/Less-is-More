"""Deterministic vector and geometry checks; no WLAN experiment is run."""

from copy import deepcopy
import unittest

import numpy as np

from model_calibration.threshold_space import (
    ThresholdSpace, hypervolume_2d_minimize, pareto_mask_minimize,
)


class ThresholdSpaceTests(unittest.TestCase):
    def test_round_trip_preserves_native_and_zero_length_keys_without_aliasing(self):
        horizons = {151: 1, '(8, 3)': 0, (3, 3): 2.0, '38': 1, (2, 3): 0}
        before = deepcopy(horizons)
        space = ThresholdSpace(horizons)
        self.assertEqual(space.class_keys, ((2, 3), (3, 3), '(8, 3)', '38', 151))
        self.assertEqual(space.canonical_keys, ('(2, 3)', '(3, 3)', '(8, 3)', '38', '151'))
        self.assertEqual(space.dimension, 4)
        sequences = {(2, 3): [], '(3, 3)': [.1, .2], (8, 3): [], 38: [.3], '151': [.4]}
        vector = space.flatten(sequences)
        np.testing.assert_array_equal(vector, [.1, .2, .3, .4])
        unpacked = space.unflatten(vector)
        self.assertEqual(tuple(unpacked), space.class_keys)
        np.testing.assert_array_equal(space.flatten(unpacked), vector)
        self.assertEqual(unpacked[(2, 3)].shape, (0,))
        self.assertEqual(unpacked['(8, 3)'].shape, (0,))
        unpacked[(3, 3)][0] = .9
        self.assertEqual(vector[0], .1)
        self.assertEqual(sequences['(3, 3)'][0], .1)
        self.assertEqual(horizons, before)

    def test_order_is_numeric_and_independent_of_mapping_insertion(self):
        horizons = {'151': 1, (10, 3): 1, (2, 3): 1, '38': 1, '8': 1}
        a = ThresholdSpace(horizons)
        b = ThresholdSpace(dict(reversed(list(horizons.items()))))
        self.assertEqual(a.class_keys, ((2, 3), (10, 3), '8', '38', '151'))
        self.assertEqual(a.class_keys, b.class_keys)

    def test_invalid_horizons_and_zero_total_dimension(self):
        for horizons in ({}, {(3, 3): 0, '38': 0}):
            with self.subTest(horizons=horizons), self.assertRaisesRegex(ValueError, 'total dimension is zero'):
                ThresholdSpace(horizons)
        for value in (-1, 1.5, np.nan, np.inf, True, '2'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ThresholdSpace({(3, 3): value})
        with self.assertRaisesRegex(ValueError, 'Duplicate aliases'):
            ThresholdSpace({(3, 3): 1, '(3, 3)': 1})

    def test_rejects_wrong_lengths_bounds_and_aliases(self):
        space = ThresholdSpace({(3, 3): 2, '38': 0})
        for invalid in ([.1], [.1, .2, .3], [[.1, .2]], [np.nan, .2], [np.inf, .2],
                        [-.1, .2], [.1, 1.1], [True, False], ['.1', '.2']):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    space.flatten({(3, 3): invalid, '38': []})
                with self.assertRaises(ValueError):
                    space.unflatten(invalid)
        with self.assertRaisesRegex(ValueError, 'exactly the horizon classes'):
            space.flatten({(3, 3): [0, 1]})
        with self.assertRaisesRegex(ValueError, 'Duplicate aliases'):
            space.flatten({(3, 3): [0, 1], '(3, 3)': [0, 1], '38': []})


class HypervolumeTests(unittest.TestCase):
    def test_pareto_dominance_preserves_equal_points_and_negative_values(self):
        points = [[1, 4], [3, 2], [3, 2], [4, 3], [1, 5], [6, -1]]
        np.testing.assert_array_equal(pareto_mask_minimize(points), [True, True, True, False, False, True])
        self.assertEqual(pareto_mask_minimize([]).shape, (0,))

    def test_known_union_volume_including_duplicates_and_outside_reference(self):
        points = [[1, 4], [3, 2], [3, 2], [4, 3], [6, 0], [0, 6], [5, 5]]
        self.assertEqual(hypervolume_2d_minimize(points, [5, 5]), 8.)
        self.assertEqual(hypervolume_2d_minimize([[1, 4]], [5, 5]), 4.)
        self.assertEqual(hypervolume_2d_minimize([], [5, 5]), 0.)
        self.assertEqual(hypervolume_2d_minimize([[5, 5], [5, 3], [4, 5]], [5, 5]), 0.)

    def test_overhead_and_negative_learning_performance_have_correct_orientation(self):
        points = np.array([[2., -3.], [4., -5.], [5., -2.]])
        original = points.copy()
        self.assertEqual(hypervolume_2d_minimize(points, [6, 0]), 16.)
        self.assertEqual(hypervolume_2d_minimize(points + [100, 20], [106, 20]), 16.)
        np.testing.assert_array_equal(points, original)
        history = [hypervolume_2d_minimize(points[:i], [6, 0]) for i in range(4)]
        np.testing.assert_array_equal(history, [0., 12., 16., 16.])

    def test_equal_first_coordinate_and_input_order_do_not_change_area(self):
        points = [[1, 4], [1, 2], [3, 1]]
        self.assertEqual(hypervolume_2d_minimize(points, [5, 5]), 14.)
        self.assertEqual(hypervolume_2d_minimize(points[::-1], [5, 5]), 14.)

    def test_invalid_points_and_reference_fail_explicitly(self):
        for points in ([1, 2], [[1, 2, 3]], [[np.nan, 2]], [[1, np.inf]],
                       [[True, False]], [['1', '2']], np.empty((0, 3))):
            with self.subTest(points=points):
                with self.assertRaisesRegex(ValueError, 'shape \\(n, 2\\)'):
                    pareto_mask_minimize(points)
                with self.assertRaisesRegex(ValueError, 'shape \\(n, 2\\)'):
                    hypervolume_2d_minimize(points, [5, 5])
        for reference in ([1], [1, 2, 3], [[1, 2]], [1, np.inf], [True, False]):
            with self.subTest(reference=reference), self.assertRaisesRegex(ValueError, 'reference_point'):
                hypervolume_2d_minimize([[0, 0]], reference)


if __name__ == '__main__':
    unittest.main()

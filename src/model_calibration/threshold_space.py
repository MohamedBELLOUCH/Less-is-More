"""Threshold-vector encoding and exact two-objective minimization utilities.

These helpers do not generate scenarios, train agents, or evaluate rewards.
"""

import ast

import numpy as np

from .objective import _indexed, _key, integer_horizons


def _class_order(key):
    """Sort by device counts, then channel number; never by string spelling."""
    if key.startswith('('):
        n, m = ast.literal_eval(key)
        return (0, n, m)
    return (1, int(key))


def _unit_vector(values, length, name):
    array = np.asarray(values)
    if (array.ndim != 1 or array.dtype.kind not in 'iuf'
            or len(array) != length or not np.isfinite(array).all()
            or np.any(array < 0) or np.any(array > 1)):
        raise ValueError(f'{name} must contain exactly {length} finite values in [0, 1]')
    return array.astype(float, copy=True)


class ThresholdSpace:
    """Encode one dictionary of median-length sequences as a vector in [0, 1]^d.

    RAPSOVA classes are ordered numerically by (STA count, AP count), followed
    by SR channels ordered numerically. ``unflatten`` retains the input horizon
    dictionary's key types and every zero-length class. ``flatten`` also accepts
    equivalent registry JSON keys. Returned arrays never alias the inputs.
    """

    def __init__(self, horizon_medians):
        horizons = integer_horizons(horizon_medians)
        native_keys = {_key(key): key for key in horizon_medians}
        self.canonical_keys = tuple(sorted(horizons, key=_class_order))
        self.class_keys = tuple(native_keys[key] for key in self.canonical_keys)
        self.horizons = {native_keys[key]: horizons[key] for key in self.canonical_keys}
        self.slices = {}
        self.dimension = 0
        for key in self.class_keys:
            stop = self.dimension + self.horizons[key]
            self.slices[key] = slice(self.dimension, stop)
            self.dimension = stop
        if self.dimension == 0:
            raise ValueError('BO requires at least one positive class horizon; total dimension is zero')

    def flatten(self, threshold_sequences):
        """Validate and concatenate sequences using the fixed class order."""
        sequences = _indexed(threshold_sequences, 'threshold_sequences')
        if set(sequences) != set(self.canonical_keys):
            raise ValueError('threshold_sequences must contain exactly the horizon classes')
        return np.concatenate([
            _unit_vector(sequences[canonical], self.horizons[native],
                         f'Threshold sequence for {canonical}')
            for canonical, native in zip(self.canonical_keys, self.class_keys)
        ])

    def unflatten(self, vector):
        """Return a fresh dictionary and arrays for a single candidate vector."""
        values = _unit_vector(vector, self.dimension, 'Threshold vector')
        return {key: values[self.slices[key]].copy() for key in self.class_keys}


def _objective_points(points):
    values = np.asarray(points)
    if values.ndim == 1 and values.size == 0:
        values = np.empty((0, 2), dtype=float)
    if (values.ndim != 2 or values.shape[1] != 2
            or values.dtype.kind not in 'iuf' or not np.isfinite(values).all()):
        raise ValueError('Objective points must be a finite numeric array of shape (n, 2)')
    return values.astype(float, copy=True)


def pareto_mask_minimize(points):
    """Mark all nondominated points when both objectives are minimized.

    Equal points are all retained: a point dominates another only if it is no
    worse in both objectives and strictly better in at least one.
    """
    values = _objective_points(points)
    return np.array([
        not np.any(np.all(values <= point, axis=1) & np.any(values < point, axis=1))
        for point in values
    ], dtype=bool)


def hypervolume_2d_minimize(points, reference_point):
    """Exact dominated area for minimization against a supplied fixed reference.

    Only points weakly better than the reference in both objectives contribute.
    No normalization or moving reference is applied. Negative objective values
    (such as minus learning performance) are valid.
    """
    values = _objective_points(points)
    reference = np.asarray(reference_point)
    if (reference.shape != (2,) or reference.dtype.kind not in 'iuf'
            or not np.isfinite(reference).all()):
        raise ValueError('reference_point must contain two finite numeric values')
    reference = reference.astype(float, copy=True)
    values = values[np.all(values <= reference, axis=1)]
    if not len(values):
        return 0.0
    # Sweep from smaller x to larger x. Dominated points and duplicates add no
    # new height, so an explicit quadratic Pareto filter is unnecessary here.
    values = values[np.argsort(values[:, 0], kind='stable')]
    previous_y = reference[1]
    area = 0.0
    for x, y in values:
        if y < previous_y:
            area += (reference[0] - x) * (previous_y - y)
            previous_y = y
    if not np.isfinite(area):
        raise ValueError('Hypervolume exceeds finite floating-point range; rescale objective units')
    return float(area)

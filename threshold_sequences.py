"""Validation of per-MDP-class threshold sequences."""

from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np


def validate_threshold_sequences(scenario, threshold_sequences):
    """Copy one finite numeric sequence of exactly H entries for every class."""
    params = scenario["simulation_params"]
    horizons = params.get("mdp_horizons")
    if not isinstance(horizons, Mapping):
        raise ValueError("Strategy 2 requires simulation_params['mdp_horizons']")
    n_max, m_max = params["controller_capacity"]
    classes = {(n, m) for n in range(2, n_max + 1)
               for m in range(2, m_max + 1)}
    if set(horizons) != classes:
        raise ValueError("mdp_horizons must specify every class within controller_capacity")
    if not isinstance(threshold_sequences, Mapping):
        raise TypeError("threshold_sequences must be a dictionary keyed by (STA count, AP count)")
    if set(threshold_sequences) != classes:
        missing = classes - set(threshold_sequences)
        extra = set(threshold_sequences) - classes
        raise ValueError(f"Threshold sequence classes do not match: missing={missing}, extra={extra}")
    sequences = {}
    for pair in sorted(classes):
        horizon = horizons[pair]
        if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 0:
            raise ValueError(f"Horizon for {pair} must be a nonnegative integer")
        values = threshold_sequences[pair]
        if (isinstance(values, (str, bytes))
                or not isinstance(values, (Sequence, np.ndarray))):
            raise TypeError(f"Thresholds for {pair} must be a one-dimensional numeric sequence")
        if isinstance(values, np.ndarray) and values.ndim != 1:
            raise ValueError(f"Thresholds for {pair} must be one-dimensional")
        if len(values) != horizon:
            raise ValueError(f"Threshold sequence for {pair} has length {len(values)}; expected {horizon}")
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
               or not np.isfinite(float(value)) for value in values):
            raise ValueError(f"Thresholds for {pair} must be finite real numbers")
        if any(not 0 <= value <= 20 for value in values):
            raise ValueError(f"Thresholds for {pair} must lie in [0, 20]")
        sequences[pair] = tuple(float(value) for value in values)
    return sequences


class ThresholdSchedule:
    """Consume one entry per class triggering instant, then use its maximum."""

    def __init__(self, scenario, threshold_sequences, max_thresholds=None):
        self.sequences = validate_threshold_sequences(scenario, threshold_sequences)
        if max_thresholds is None:
            max_thresholds = {pair: 20 for pair in self.sequences}
        if not isinstance(max_thresholds, Mapping) or set(max_thresholds) != set(self.sequences):
            raise ValueError("max_thresholds must specify a maximum for every MDP class")
        self.maxima = {}
        for pair, value in max_thresholds.items():
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(float(value)) or not 0 <= value <= 20):
                raise ValueError(f"Maximum threshold for {pair} must be a finite number in [0, 20]")
            if any(threshold > value for threshold in self.sequences[pair]):
                raise ValueError(f"Sequence for {pair} exceeds its specified maximum {value}")
            self.maxima[pair] = float(value)
        self.event_counts = dict.fromkeys(self.sequences, 0)

    def next_threshold(self, pair):
        index = self.event_counts[pair]
        self.event_counts[pair] += 1
        values = self.sequences[pair]
        return values[index] if index < len(values) else self.maxima[pair]

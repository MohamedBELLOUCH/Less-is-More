"""AP alternating renewal process from Section III-A of the paper."""

from numbers import Real

import numpy as np


def validate_ap_means(alpha_2, alpha_3):
    """Return the mean active/inactive durations, expressed in seconds."""
    for name, value in (("alpha_2", alpha_2), ("alpha_3", alpha_3)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be a positive finite mean duration in seconds")
    return float(alpha_2), float(alpha_3)


class APActivation:
    """Alternate Exp(mean=alpha_2) on and Exp(mean=alpha_3) off periods.

    Every AP starts active at t=0, as u[a, 1]=0 in the paper. Transition times
    are continuous and are never rounded to the simulation's decision grid.
    ``intervals`` contains complete sampled active intervals, including the
    current interval's future end; it can be shared with an AP object directly.
    """

    def __init__(self, alpha_2, alpha_3, rng=None):
        self.alpha_2, self.alpha_3 = validate_ap_means(alpha_2, alpha_3)
        self.rng = np.random if rng is None else rng
        self.active = True
        self.last_time = 0.0
        self.next_change = self._next_time(0.0, self.alpha_2)
        self.intervals = [[0.0, self.next_change]]

    def _next_time(self, start, mean):
        end = start + float(self.rng.exponential(scale=mean))
        # Protect progress against a zero draw or floating-point underflow.
        return end if end > start else float(np.nextafter(start, np.inf))

    def advance(self, t):
        if not np.isfinite(t) or t < self.last_time:
            raise ValueError("AP activation time must be finite and nondecreasing")
        while self.next_change <= t:
            start = self.next_change
            self.active = not self.active
            mean = self.alpha_2 if self.active else self.alpha_3
            self.next_change = self._next_time(start, mean)
            if self.active:
                self.intervals.append([start, self.next_change])
        self.last_time = t
        return self.active


def ap_activation_intervals(horizon, alpha_2, alpha_3, rng=None):
    """Generate active intervals intersecting [0, horizon), without clipping.

    Retaining the last sampled end avoids treating a censored period as a
    complete exponential sample. Scenario generation still stops at its horizon.
    """
    if not np.isfinite(horizon) or horizon < 0:
        raise ValueError("horizon must be nonnegative and finite")
    process = APActivation(alpha_2, alpha_3, rng=rng)
    process.advance(horizon)
    return [interval for interval in process.intervals if interval[0] < horizon]

"""Continuous-time grid random walk and holding-time field (paper Eqs. 4-5)."""

from bisect import bisect_right
from numbers import Integral, Real

import numpy as np


def _positive(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _rectangle(area):
    rectangle = np.asarray(area, dtype=float)
    if (rectangle.shape != (4,) or not np.isfinite(rectangle).all()
            or rectangle[0] > rectangle[1] or rectangle[2] > rectangle[3]):
        raise ValueError("Mobility area must be (xmin, xmax, ymin, ymax)")
    return rectangle


class STARegionSampler:
    """Sample one fixed, axis-aligned rectangular mobility region per STA.

    Side lengths are independent normal proposals with the requested mean and
    variance. Reject nonpositive/oversized sides, then place the lower corner
    uniformly among placements contained in the network window. Reject a whole
    proposal if its alpha_6 lattice has no edge. These physical constraints
    condition the normal distribution; lengths are never clipped or rounded.
    """

    def __init__(self, area, side_mean, side_variance, alpha_6, rng=None):
        self.area = _rectangle(area)
        self.side_mean = _positive(side_mean, 'sta_region_side_mean')
        if (isinstance(side_variance, (bool, np.bool_))
                or not isinstance(side_variance, Real)
                or not np.isfinite(side_variance) or side_variance < 0):
            raise ValueError('sta_region_side_variance must be nonnegative and finite')
        self.side_std = float(np.sqrt(side_variance))
        self.alpha_6 = _positive(alpha_6, 'alpha_6')
        self.low = self.area[[0, 2]]
        self.high = self.area[[1, 3]]
        self.extents = self.high - self.low
        self._rng = rng
        sizes = np.floor(self.high / self.alpha_6) - np.ceil(self.low / self.alpha_6) + 1
        if np.any(self.extents <= 0) or np.any(sizes < 1) or np.prod(sizes) < 2:
            raise ValueError('Network area must contain a valid mobility grid with an edge')
        if self.side_std == 0 and (np.any(self.side_mean > self.extents)
                                  or self.side_mean < self.alpha_6):
            raise ValueError('Constant rectangle sides cannot fit a valid mobility region')

    def sample(self):
        rng = np.random if self._rng is None else self._rng
        for _ in range(10000):
            sides = np.asarray(rng.normal(self.side_mean, self.side_std, size=2))
            if not np.isfinite(sides).all() or np.any(sides <= 0) or np.any(sides > self.extents):
                continue
            lower = rng.uniform(self.low, self.high - sides)
            upper = lower + sides
            sizes = np.floor(upper / self.alpha_6) - np.ceil(lower / self.alpha_6) + 1
            if np.any(sizes < 1) or np.prod(sizes) < 2:
                continue
            return (float(lower[0]), float(upper[0]), float(lower[1]), float(upper[1]))
        raise ValueError(
            'Could not sample a valid STA rectangle after 10000 attempts; '
            'check sta_region_side_mean, sta_region_side_variance, area_sides and alpha_6'
        )


def regions_from_params(params):
    """Create the common region sampler used by all scenario generation paths."""
    width, height = params['area_sides']
    return STARegionSampler(
        (0, width, 0, height), params['sta_region_side_mean'],
        params['sta_region_side_variance'], params['alpha_6'],
    )


class HoldingTimeField:
    """One realization of W: locations uniform in the area, marks uniform in [0,1]."""

    def __init__(self, points, values, alpha_7):
        self.alpha_7 = _positive(alpha_7, 'alpha_7')
        self.points = np.array(points, dtype=float, copy=True)
        self.values = np.array(values, dtype=float, copy=True)
        if (self.points.ndim != 2 or self.points.shape[1] != 2 or len(self.points) == 0
                or self.values.shape != (len(self.points),)
                or not np.isfinite(self.points).all()
                or not np.isfinite(self.values).all()
                or np.any(self.values <= 0) or np.any(self.values > 1)):
            raise ValueError("Field requires finite 2-D points and marks in (0, 1]")

    @classmethod
    def sample(cls, area, alpha_7, count=25, rng=None):
        bounds = _rectangle(area)
        _positive(alpha_7, 'alpha_7')
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("mobility_field_points must be a positive integer")
        rng = np.random if rng is None else rng
        points = rng.uniform([bounds[0], bounds[2]], [bounds[1], bounds[3]], (count, 2))
        values = rng.uniform(0, 1, count)
        # Zero has probability zero in the continuous model; redraw machine zeros.
        while np.any(values == 0):
            mask = values == 0
            values[mask] = rng.uniform(0, 1, int(mask.sum()))
        return cls(points, values, alpha_7)

    def mean(self, position):
        distances = np.sum((self.points - np.asarray(position)) ** 2, axis=1)
        # Subtract the nearest distance before scaling to avoid all-zero weights.
        with np.errstate(over='ignore'):
            exponents = -.5 * ((distances - distances.min()) / self.alpha_7) / self.alpha_7
        weights = np.exp(exponents)
        return float(np.dot(weights, self.values) / weights.sum())


def field_from_params(params):
    width, height = params['area_sides']
    _positive(width, 'area width')
    _positive(height, 'area height')
    _positive(params['alpha_6'], 'alpha_6')
    return HoldingTimeField.sample(
        (0, width, 0, height), params['alpha_7'], params.get('mobility_field_points', 25)
    )


class GridMobility:
    """Implicit rectangular alpha_6 lattice; no full grid allocation is needed.

    Positions are piecewise constant. History keys and next_jump are absolute
    simulation times. A field is shared across all STAs in the scenario.
    """

    def __init__(self, area, alpha_6, field, start_time=0., rng=None):
        self.alpha_6 = _positive(alpha_6, 'alpha_6')
        self.area = _rectangle(area)
        self.field = field
        self._rng = rng  # None uses NumPy's global RNG without storing a module in pickles.
        self.lower = np.ceil(self.area[[0, 2]] / self.alpha_6).astype(np.int64)
        self.upper = np.floor(self.area[[1, 3]] / self.alpha_6).astype(np.int64)
        sizes = self.upper - self.lower + 1
        if np.any(sizes < 1) or int(sizes[0]) * int(sizes[1]) < 2:
            raise ValueError("Mobility region must contain at least two neighbouring grid vertices")
        self.vertex = self.lower + np.array([self._index(int(size)) for size in sizes])
        self.times = [float(start_time)]
        self.trajectory = {float(start_time): self.vertex * self.alpha_6}
        self.next_jump = self._next_time(float(start_time))

    def _index(self, count):
        rng = np.random if self._rng is None else self._rng
        return int(rng.integers(count) if hasattr(rng, 'integers') else rng.randint(count))

    def _next_time(self, t):
        rng = np.random if self._rng is None else self._rng
        end = t + float(rng.exponential(scale=self.field.mean(self.vertex * self.alpha_6)))
        return end if end > t else float(np.nextafter(t, np.inf))

    def neighbours(self):
        candidates = []
        for axis in range(2):
            for step in (-1, 1):
                vertex = self.vertex.copy()
                vertex[axis] += step
                if np.all(vertex >= self.lower) and np.all(vertex <= self.upper):
                    candidates.append(vertex)
        return candidates

    def advance(self, t):
        while self.next_jump <= t:
            jump_time = self.next_jump
            neighbours = self.neighbours()
            self.vertex = neighbours[self._index(len(neighbours))]
            self.times.append(jump_time)
            self.trajectory[jump_time] = self.vertex * self.alpha_6
            self.next_jump = self._next_time(jump_time)

    def position_at(self, t):
        if t < self.times[0]:
            raise ValueError("Cannot query a STA position before its arrival")
        if t >= self.next_jump:
            raise ValueError("Mobility trajectory has not been generated up to this time")
        return self.trajectory[self.times[bisect_right(self.times, t) - 1]]

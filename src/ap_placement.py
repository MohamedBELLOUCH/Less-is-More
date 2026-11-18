"""Stationary Neyman-Scott AP placement, observed inside a rectangle."""

from numbers import Real

import numpy as np


def _positive(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def neyman_scott_AP_placement(mean_aps, window, alpha_1, sigma, rng=None):
    """Sample the paper's process with uniform-disk offspring of radius sigma.

    Parent intensity is alpha_1 * mean_aps / area(window); offspring counts
    are Poisson(1 / alpha_1). Parents are sampled in a sigma-padded window,
    including outside parents whose offspring can enter the observation window.
    Only offspring inside window are returned. Thus mean_aps is an expectation,
    not a fixed count, and boundary clipping does not lower its expectation.
    """
    mean_aps = _positive(mean_aps, 'N_APs (expected AP count)')
    alpha_1 = _positive(alpha_1, 'alpha_1')
    sigma = _positive(sigma, 'ap_placement_sigma')
    bounds = np.asarray(window, dtype=float)
    if (bounds.shape != (4,) or not np.isfinite(bounds).all()
            or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]):
        raise ValueError('AP window must be (xmin, xmax, ymin, ymax) with positive area')
    xmin, xmax, ymin, ymax = bounds
    area = (xmax - xmin) * (ymax - ymin)
    low = np.array([xmin, ymin]) - sigma
    high = np.array([xmax, ymax]) + sigma
    rng = np.random if rng is None else rng
    parent_count = rng.poisson(alpha_1 * mean_aps * np.prod(high - low) / area)
    parents = rng.uniform(low, high, size=(parent_count, 2))
    offspring_counts = rng.poisson(1 / alpha_1, size=parent_count)
    origins = np.repeat(parents, offspring_counts, axis=0)
    # sqrt(U) gives uniform area density within each offspring disk.
    radii = sigma * np.sqrt(rng.uniform(0, 1, size=len(origins)))
    angles = rng.uniform(0, 2 * np.pi, size=len(origins))
    positions = origins + radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    inside = ((positions[:, 0] >= xmin) & (positions[:, 0] <= xmax)
              & (positions[:, 1] >= ymin) & (positions[:, 1] <= ymax))
    return positions[inside]


def positions_from_params(params, placement=None):
    """Default to Neyman-Scott; retain explicit two-argument placement callbacks."""
    width, height = params['area_sides']
    window = (0, width, 0, height)
    if placement is not None:
        return placement(params['N_APs'], window)
    return neyman_scott_AP_placement(
        params['N_APs'], window, params['alpha_1'], params['ap_placement_sigma']
    )

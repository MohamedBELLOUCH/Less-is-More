"""Exact Xi-driven OU reward trajectories in cumulative-episode units."""

import numpy as np


def simulate_rewards_from_xi(xi, features, episode_count, *, n_paths=1, seed=2026):
    """Exact OU transitions; all four parameters come from x @ Xi."""
    from numbers import Integral

    xi, features = np.asarray(xi, dtype=float), np.asarray(features, dtype=float)
    if xi.shape != (4, 4) or features.shape != (4,) or not np.isfinite(xi).all() or not np.isfinite(features).all():
        raise ValueError("Xi must be finite 4x4 and features a finite incoming 4-vector")
    for name, value, minimum in (("episode_count", episode_count, 1), ("n_paths", n_paths, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    with np.errstate(over="raise", invalid="raise"):
        predicted = features @ xi
        rate, equilibrium, volatility = np.exp(predicted[:3])
    if not np.isfinite(predicted).all() or not np.all(np.array([rate, equilibrium, volatility]) > 0):
        raise ValueError("Xi predicts nonfinite or numerically zero OU parameters; inspect the calibration fit")
    initial_reward = float(predicted[3])  # Untransformed fourth target; no observed reward is used.
    decay = float(np.exp(-rate))
    # expm1 is accurate for slow mean reversion. Above rate=350 the numerator
    # equals 1 at float precision; this branch also avoids overflow in 2*rate.
    variance_factor = (0.5 / rate if rate > 350. else -0.5 * np.expm1(-2. * rate) / rate)
    innovation_std = float(volatility * np.sqrt(variance_factor))
    if not np.isfinite(innovation_std):
        raise ValueError("Xi predicts a nonfinite OU innovation scale")
    rng = np.random.default_rng(seed)  # Does not reset the notebook/training RNG.
    paths = np.empty((n_paths, episode_count), dtype=float)
    paths[:, 0] = initial_reward
    with np.errstate(over="raise", invalid="raise"):
        for episode in range(1, episode_count):
            paths[:, episode] = (decay * paths[:, episode - 1]
                                 + (-np.expm1(-rate)) * equilibrium
                                 + innovation_std * rng.standard_normal(n_paths))
    if not np.isfinite(paths).all():
        raise ValueError("Nonfinite simulated rewards; inspect Xi before interpreting the comparison")
    lower, upper = np.quantile(paths, [.05, .95], axis=0)
    return {"paths": paths, "mean": paths.mean(axis=0), "lower": lower, "upper": upper,
            "predicted_parameters": np.r_[rate, equilibrium, volatility, initial_reward]}

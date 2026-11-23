"""Exact Xi-driven OU reward trajectories in cumulative-episode units."""

import numpy as np


def _bounded_ou_rewards(predicted, episode_count, n_paths, rng, bounds):
    """Clip episode rewards, evaluating unrepresentable transitions in log space."""
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1]:
        raise ValueError('reward_bounds must be finite with 0 <= lower < upper')
    lower, upper = bounds
    paths = np.empty((n_paths, episode_count), dtype=float)
    limited = np.zeros_like(paths, dtype=bool)
    below = above = 0
    if episode_count:
        initial = predicted[3]
        paths[:, 0] = np.clip(initial, lower, upper)
        limited[:, 0] = (initial < lower) or (initial > upper)
        below += n_paths * int(initial < lower)
        above += n_paths * int(initial > upper)
    if episode_count > 1:
        log_rate, log_equilibrium, log_volatility = predicted[:3]
        with np.errstate(over='ignore', under='ignore'):
            rate = np.exp(log_rate)
        log_decay = -rate
        if log_rate > np.log(350.):
            log_gain, log_variance = 0., -np.log(2.) - log_rate
        elif log_rate < np.log(np.finfo(float).tiny):
            log_gain, log_variance = log_rate, 0.
        else:
            log_gain = np.log(-np.expm1(-rate))
            log_variance = np.log(-np.expm1(-2. * rate)) - np.log(2.) - log_rate
        log_mean, log_std = log_gain + log_equilibrium, log_volatility + .5 * log_variance
        log_upper = np.log(upper)
        for episode in range(1, episode_count):
            noise = rng.standard_normal(n_paths)
            with np.errstate(divide='ignore', under='ignore'):
                log_positive = np.logaddexp(log_decay + np.log(paths[:, episode - 1]), log_mean)
                log_noise = log_std + np.log(np.abs(noise))
            log_value = np.logaddexp(log_positive, log_noise)
            negative_noise = noise < 0
            positive_difference = negative_noise & (log_positive > log_noise)
            negative_result = negative_noise & (log_positive < log_noise)
            log_value[negative_noise & ~positive_difference] = -np.inf
            with np.errstate(divide='ignore', under='ignore'):
                log_value[positive_difference] = (log_positive[positive_difference]
                    + np.log(-np.expm1(log_noise[positive_difference] - log_positive[positive_difference])))
            high = log_value > log_upper
            low = negative_result | ((log_value < np.log(lower)) if lower > 0 else False)
            with np.errstate(under='ignore'):
                paths[:, episode] = np.clip(np.exp(np.minimum(log_value, log_upper)), lower, upper)
            paths[high, episode] = upper
            limited[:, episode] = high | low
            below += int(low.sum())
            above += int(high.sum())
    return paths, dict(bounds=tuple(map(float, bounds)), limited_episode_count=int(limited.sum()),
                       below_minimum=below, above_maximum=above,
                       limited_path_episode_indices=np.argwhere(limited).tolist(),
                       unbounded_initial_reward=float(predicted[3]),
                       rule='clip each episode reward before it feeds later predictions')


def simulate_rewards_from_xi(xi, features, episode_count, *, n_paths=1, seed=2026,
                             simulation_duration=None, episode_end_times=None, residual_covariance=None,
                             reward_bounds=None):
    """Exact OU transitions; all four parameters come from x @ Xi.

    Evaluate extreme transition coefficients in log space, without clipping Xi
    predictions. ``log_ou_parameters`` remains finite even when an individual
    parameter in ``predicted_parameters`` exceeds float64 (inf) or underflows
    (0). Such a parameter can still yield a representable exact transition.
    Unrepresentable rewards raise FloatingPointError for the batch collector.
    A physical cutoff requires the original episode_end_times in seconds; only
    completed episodes are returned, using the same seeded OU trajectory prefix.
    Optional residual_covariance adds one Gaussian log-target residual per call
    before computing the OU coefficients. Omit it for the legacy Xi-only model.
    Explicit reward_bounds opt into bounded TEST trajectories and return a
    reward_limit_audit. Xi and its predicted OU parameters are not modified.
    """
    from numbers import Integral

    xi, features = np.asarray(xi, dtype=float), np.asarray(features, dtype=float)
    if xi.shape != (4, 4) or features.shape != (4,) or not np.isfinite(xi).all() or not np.isfinite(features).all():
        raise ValueError("Xi must be finite 4x4 and features a finite incoming 4-vector")
    for name, value, minimum in (("episode_count", episode_count, 1), ("n_paths", n_paths, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    timing = {}
    if simulation_duration is not None and episode_end_times is None:
        raise ValueError('episode_end_times is required to apply simulation_duration to reward predictions')
    if episode_end_times is not None:
        times = np.asarray(episode_end_times)
        if (times.shape != (episode_count,) or times.dtype.kind not in 'iuf'
                or not np.isfinite(times).all() or times[0] < 0 or times[-1] <= 0
                or np.any(np.diff(times) <= 0)):
            raise ValueError('episode_end_times must contain one increasing finite time per episode')
        from scenario_duration import resolve_simulation_duration
        end = resolve_simulation_duration(simulation_duration, times[-1])
        times = times[times <= end]
        episode_count = len(times)
        timing = {'episode_end_times': times.copy(), 'simulation_duration': end,
                  'prediction_end_time': float(times[-1]) if len(times) else 0.}
    rng = np.random.default_rng(seed)
    with np.errstate(over="raise", invalid="raise"):
        predicted = features @ xi
    if residual_covariance is not None:
        covariance = np.asarray(residual_covariance, dtype=float)
        if (covariance.shape != (4, 4) or not np.isfinite(covariance).all()
                or not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12)):
            raise ValueError('residual_covariance must be a finite symmetric 4x4 matrix')
        eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
        tolerance = 1e-10 * max(1., np.linalg.norm(covariance, ord=2))
        if eigenvalues.min() < -tolerance:
            raise ValueError('residual_covariance must be positive semidefinite')
        # One log-target residual per local visit/segment; no clipping of rewards.
        if np.any(covariance):
            predicted = predicted + (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.))) @ rng.standard_normal(4)
    if not np.isfinite(predicted).all():
        raise FloatingPointError("Xi predicts nonfinite log OU parameters or initial reward")
    # Parameter magnitudes are diagnostic metadata; the transition, rather than
    # exp(log(rate)) itself, determines whether the reward can be represented.
    with np.errstate(over="ignore", under="ignore"):
        rate, equilibrium, volatility = np.exp(predicted[:3])
    initial_reward = float(predicted[3])  # Untransformed fourth target; no observed reward is used.
    if reward_bounds is not None:
        paths, audit = _bounded_ou_rewards(predicted, episode_count, n_paths, rng, reward_bounds)
        lower, upper = np.quantile(paths, [.05, .95], axis=0) if episode_count else (np.empty(0), np.empty(0))
        return {"paths": paths, "mean": paths.mean(axis=0), "lower": lower, "upper": upper, **timing,
                "predicted_parameters": np.r_[rate, equilibrium, volatility, initial_reward],
                "log_ou_parameters": predicted[:3].copy(), 'reward_limit_audit': audit}
    if episode_count > 1:
        ordinary = np.isfinite([rate, equilibrium, volatility]).all() and min(rate, equilibrium, volatility) > 0
        if ordinary:
            # Preserve ordinary predictions and their seeded trajectories exactly.
            decay = float(np.exp(-rate))
            variance_factor = (0.5 / rate if rate > 350. else -0.5 * np.expm1(-2. * rate) / rate)
            with np.errstate(over="ignore", invalid="ignore"):
                innovation_std = float(volatility * np.sqrt(variance_factor))
            mean_shift = (-np.expm1(-rate)) * equilibrium
            ordinary = np.isfinite(innovation_std)
        if not ordinary:
            log_rate, log_equilibrium, log_volatility = predicted[:3]
            if log_rate > np.log(350.):
                # 1-exp(-2*rate) rounds to 1. Compute sigma/sqrt(2*rate)
                # without ever forming rate, sigma, or their squared values.
                decay, log_gain = float(np.exp(-rate)), 0.
                log_variance_factor = -np.log(2.) - log_rate
            elif log_rate < np.log(np.finfo(float).tiny):
                decay, log_gain, log_variance_factor = 1., log_rate, 0.
            else:
                decay = float(np.exp(-rate))
                log_gain = np.log(-np.expm1(-rate))
                log_variance_factor = np.log(-np.expm1(-2. * rate)) - np.log(2.) - log_rate
            log_mean_shift = log_gain + log_equilibrium
            log_innovation_std = log_volatility + .5 * log_variance_factor
            log_float_max = np.log(np.finfo(float).max)
            if max(log_mean_shift, log_innovation_std) > log_float_max:
                raise FloatingPointError(
                    'Xi predicts an unrepresentable reward transition: '
                    f'log(mean shift)={log_mean_shift:.6g}, '
                    f'log(innovation std)={log_innovation_std:.6g}; '
                    f'float64 limit={log_float_max:.6g}. '
                    f'Input features={features.tolist()}; '
                    f'predicted targets={predicted.tolist()}. '
                    'The reward forecast diverged; log-space arithmetic cannot '
                    'represent this transition without changing the model.')
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                mean_shift = np.exp(log_mean_shift)
                innovation_std = np.exp(log_innovation_std)
    paths = np.empty((n_paths, episode_count), dtype=float)
    if episode_count:
        paths[:, 0] = initial_reward
    with np.errstate(over="raise", invalid="raise"):
        for episode in range(1, episode_count):
            paths[:, episode] = (decay * paths[:, episode - 1]
                                 + mean_shift
                                 + innovation_std * rng.standard_normal(n_paths))
    if not np.isfinite(paths).all():
        raise FloatingPointError("Nonfinite simulated rewards; inspect Xi before interpreting the comparison")
    lower, upper = np.quantile(paths, [.05, .95], axis=0) if episode_count else (np.empty(0), np.empty(0))
    return {"paths": paths, "mean": paths.mean(axis=0), "lower": lower, "upper": upper, **timing,
            "predicted_parameters": np.r_[rate, equilibrium, volatility, initial_reward],
            "log_ou_parameters": predicted[:3].copy()}

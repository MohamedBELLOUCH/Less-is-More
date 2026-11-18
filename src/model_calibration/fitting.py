"""Positive OU maximum likelihood with PyMLE, then multivariate OLS."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from pymle.core.TransitionDensity import ExactDensity
from pymle.fit.AnalyticalMLE import AnalyticalMLE
from pymle.fit.Minimizer import ScipyMinimizer
from pymle.models import OrnsteinUhlenbeck

FEATURE_NAMES = ['x1_previous_max', 'x2_previous_mean', 'alpha_1', 'alpha_7']
TARGET_NAMES = ['log_zeta_1', 'log_zeta_2', 'log_zeta_3', 'first_reward']


class ConstantRewardsError(ValueError):
    """A constant episode series cannot identify the positive OU parameters."""


class _RecordingMinimizer(ScipyMinimizer):
    # PyMLE's EstimatedResult drops the optimizer success flag. Retain it.
    def minimize(self, function, bounds=None, guess=None):
        self.result = super().minimize(function, bounds, guess)
        return self.result


def fit_ou(rewards, options=None):
    """Fit dR = zeta1*(zeta2-R) dt + zeta3 dB with dt=1 episode.

    A positive change of reward units improves conditioning; there is no
    centering, so positivity of the fitted equilibrium has its original meaning.
    Return parameters in the ORIGINAL cumulative-reward units.
    """
    options = options or {}
    r = np.asarray(rewards, dtype=float)
    if r.ndim != 1 or len(r) < 4 or not np.isfinite(r).all():
        raise ValueError('OU fitting requires at least four finite episode rewards')
    scale = max(float(np.max(np.abs(r))), 1.)
    sample = r / scale
    if np.ptp(sample) <= 1e-12:
        raise ConstantRewardsError('Constant episode rewards cannot identify a positive OU volatility')
    lower = float(options.get('positive_floor', 1e-7))
    if not np.isfinite(lower) or lower <= 0:
        raise ValueError('ou.positive_floor must be positive and finite')
    model = OrnsteinUhlenbeck()
    trials = []
    best = None
    for rate in options.get('initial_rates', [.01, .1, 1.]):
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError('OU initial rates must be positive and finite')
        volatility = max(float(np.std(np.diff(sample))), lower * 10)
        guess = np.array([max(rate, lower), max(float(sample.mean()), lower * 10), volatility])
        optimizer = _RecordingMinimizer(method='L-BFGS-B', tol=1e-10,
                                       options={'maxiter': options.get('maxiter', 2000),
                                                'ftol': 1e-12, 'gtol': 1e-7, 'maxls': 50})
        estimator = AnalyticalMLE(sample, [(lower, None)] * 3, 1.,
                                  ExactDensity(model), minimizer=optimizer)
        with redirect_stdout(StringIO()):
            estimated = estimator.estimate_params(guess)
        result = optimizer.result
        valid = (result.success and np.isfinite(result.params).all()
                 and np.all(result.params > 0) and np.isfinite(result.value))
        trials.append({'success': bool(result.success), 'message': str(result.message),
                       'negative_log_likelihood_scaled': float(result.value)})
        if valid and (best is None or result.value < best[0]):
            best = (float(result.value), np.asarray(estimated.params).copy())
    if best is None:
        raise RuntimeError(f'All PyMLE OU fits failed: {trials}')
    nll, scaled = best
    params = scaled * np.array([1., scale, scale])
    return {'parameters': params, 'log_parameters': np.log(params),
            'log_likelihood': -nll - (len(r) - 1) * np.log(scale),
            'dt_episodes': 1., 'reward_scale': scale,
            'at_positive_floor': (scaled <= lower * 1.01).tolist(), 'trials': trials}


def regress_calibration(x, y):
    """Y = X @ Xi; allow one fixed positive alpha pair with effective rank 3.

    For a fixed pair, fit [x1,x2,1] and distribute the combined constant
    coefficient over the two alpha rows using their minimum-norm solution.
    This retains the original 4x4 Xi interface without claiming independently
    identifiable alpha effects. No extra intercept is added to X @ Xi.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 2 or x.shape[1] != 4 or y.shape != x.shape or len(x) <= 4
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Regression requires more than four finite paired 4-D observations')
    fixed_pair = np.all(x[:, 2:] == x[0, 2:]) and np.all(x[0, 2:] > 0)
    design = np.column_stack([x[:, :2], np.ones(len(x))]) if fixed_pair else x
    expected_rank = 3 if fixed_pair else 4
    scales = np.linalg.norm(design, axis=0)
    if np.any(scales == 0):
        raise ValueError('Calibration design is rank deficient; increase breadth/depth and diversify S')
    scaled_x = design / scales
    coefficients, _, rank, singular_values = np.linalg.lstsq(scaled_x, y, rcond=None)
    if rank != expected_rank:
        raise ValueError('Calibration design is rank deficient; increase breadth/depth and diversify S')
    coefficients = coefficients / scales[:, None]
    if fixed_pair:
        alpha = x[0, 2:]
        xi = np.vstack([coefficients[:2],
                        (alpha / np.dot(alpha, alpha))[:, None] * coefficients[2]])
    else:
        xi = coefficients
    residuals = y - x @ xi
    sigma = residuals.T @ residuals / (len(x) - rank)
    return {'Xi': xi, 'Sigma': sigma, 'X': x, 'Y': y, 'residuals': residuals,
            'feature_names': FEATURE_NAMES.copy(), 'target_names': TARGET_NAMES.copy(),
            'diagnostics': {'observations': len(x), 'rank': int(rank),
                            'fixed_parameter_pair': x[0, 2:].tolist() if fixed_pair else None,
                            'condition_number_scaled': float(singular_values[0] / singular_values[-1]),
                            'residual_degrees_of_freedom': int(len(x) - rank),
                            'rmse': np.sqrt(np.mean(residuals**2, axis=0)).tolist(),
                            'residual_mean': residuals.mean(axis=0).tolist()}}

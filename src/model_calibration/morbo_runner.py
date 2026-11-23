"""CPU runner for the pinned official MORBO implementation and threshold spaces.

Public objectives are minimized. The vendored algorithm internally maximizes,
so both outcomes are negated exactly once at that interface. Reported outcomes,
Pareto points and fixed-reference hypervolumes stay in minimization coordinates.
"""

from contextlib import contextmanager
from numbers import Integral
import random

import numpy as np
import torch
from tqdm import trange

from .threshold_space import ThresholdSpace, hypervolume_2d_minimize, pareto_mask_minimize


@contextmanager
def _cpu_rng(seed, threads):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_num_threads(previous_threads)


def _positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def run_morbo(objective, horizon_medians, *, steps=10, n_initial=16, batch_size=1,
              n_trust_regions=2, raw_samples=128, reference_point=None, seed=42,
              fit_maxiter=50, max_model_points=250, cpu_threads=1, progress=True,
              scalarization_directions=None):
    """Optimize a dictionary-valued domain; return archive, Pareto set and HV trace.

    ``objective(threshold_sequences)`` must return (overhead, -performance).
    ``steps`` counts acquisition iterations after the initial Sobol design.
    A restart may evaluate extra centers; ``n_evaluations`` records their cost.
    If no reference is supplied, infer it ONCE from the initial design and freeze
    it. Hypervolume is computed from the entire evaluated archive, without
    smoothing or forcing improvement. An explicit reference enables comparisons
    between runs. Neither this function nor module imports generate WLAN scenarios.
    """
    space = ThresholdSpace(horizon_medians)
    if scalarization_directions is not None:
        scalarization_directions = np.asarray(scalarization_directions, float)
        if (scalarization_directions.ndim != 2 or scalarization_directions.shape[1] != 2
                or not len(scalarization_directions) or not np.isfinite(scalarization_directions).all()
                or np.any(scalarization_directions <= 0)):
            raise ValueError('Scalarization directions must be finite positive objective pairs')
        scalarization_directions = scalarization_directions / np.linalg.norm(scalarization_directions, axis=1, keepdims=True)
    if not callable(objective):
        raise TypeError('objective must be callable')
    steps = _positive_integer(steps, 'steps')
    n_initial = _positive_integer(n_initial, 'n_initial', 2)
    batch_size = _positive_integer(batch_size, 'batch_size')
    n_trust_regions = _positive_integer(n_trust_regions, 'n_trust_regions', 2)
    raw_samples = _positive_integer(raw_samples, 'raw_samples', batch_size)
    fit_maxiter = _positive_integer(fit_maxiter, 'fit_maxiter')
    max_model_points = _positive_integer(max_model_points, 'max_model_points', n_initial)
    cpu_threads = _positive_integer(cpu_threads, 'cpu_threads')
    seed = _positive_integer(seed, 'seed', 0)
    if seed >= 2**32:
        raise ValueError('seed must be below 2**32')
    if reference_point is not None:
        reference_point = np.asarray(reference_point, dtype=float).copy()
        if reference_point.shape != (2,) or not np.isfinite(reference_point).all():
            raise ValueError('reference_point must be a finite minimization objective pair')
    try:
        from botorch.utils.sampling import draw_sobol_samples
        from third_party.morbo.gen import TS_select_batch_MORBO
        from third_party.morbo.state import TRBOState
        from third_party.morbo.trust_region import TurboHParams
    except ImportError as exc:
        raise ImportError('Install the project optimization extra (pip install -e .[optimization]) in the notebook kernel '
                          'before running MORBO; no fallback optimizer is used.') from exc

    X_records, Y_records = [], []

    def evaluate(X):
        values = []
        for row in X.detach().cpu().numpy():
            result = np.asarray(objective(space.unflatten(row)), dtype=float)
            if result.shape != (2,) or not np.isfinite(result).all():
                raise ValueError('The MORBO objective must return two finite minimization values')
            X_records.append(row.copy())
            Y_records.append(result.copy())
            values.append(result)
        # MORBO maximizes internally; F_surrogate already negates performance.
        return -torch.as_tensor(np.asarray(values), dtype=torch.double, device='cpu')

    with _cpu_rng(seed, cpu_threads):
        bounds = torch.stack((torch.zeros(space.dimension), torch.ones(space.dimension))).double()
        X_init = draw_sobol_samples(bounds=bounds, n=n_initial, q=1, seed=seed).squeeze(1)
        Y_init = evaluate(X_init)
        if reference_point is None:
            initial = np.asarray(Y_records)
            # A fixed 10% initial-range margin; constant objectives get a finite
            # scale-based margin rather than a zero-width reference rectangle.
            scale = np.maximum(np.ptp(initial, axis=0), np.maximum(np.abs(initial).max(axis=0), 1.) * .01)
            reference_point = initial.max(axis=0) + .1 * scale
        parameters = TurboHParams(
            n_initial_points=n_initial, n_trust_regions=n_trust_regions,
            batch_size=batch_size, raw_samples=raw_samples, min_tr_size=min(n_initial, 8),
            max_tr_size=max_model_points, max_reference_point=(-reference_point).tolist(),
            failure_streak=max(space.dimension // 3, 10), fit_gpytorch_options={'maxiter': fit_maxiter},
            hypervolume=True, infer_reference_point=False, use_noisy_trbo=False,
            use_simple_rff=False, restart_hv_scalarizations=True, verbose=False,
        )
        state = TRBOState(dim=space.dimension, num_outputs=2, num_objectives=2,
                         bounds=bounds, max_evals=n_initial + steps * batch_size,
                         tr_hparams=parameters)
        if scalarization_directions is not None:
            state.register_buffer('discrete_hv_weights', torch.as_tensor(scalarization_directions, dtype=torch.double))
        state.update(X=X_init, Y=Y_init, new_ind=torch.zeros(n_initial, dtype=torch.long))
        state.log_restart_points(X=X_init, Y=Y_init)
        for region in range(n_trust_regions):
            state.initialize_standard(tr_idx=region, restart=False, switch_strategy=False,
                                      X_init=X_init, Y_init=Y_init)
        state.update_data_across_trs()
        state.TR_index_history.fill_(-2)
        history = [{'step': 0, 'n_evaluations': len(Y_records),
                    'hypervolume': hypervolume_2d_minimize(Y_records, reference_point),
                    'restarted_regions': []}]
        with trange(steps, desc='MORBO', unit='step', disable=not progress) as bar:
            for step in bar:
                selection = TS_select_batch_MORBO(trbo_state=state)
                state.tabu_set.log_iteration()
                Y = evaluate(selection.X_cand)
                state.update(X=selection.X_cand, Y=Y, new_ind=selection.tr_indices)
                restart = state.update_trust_regions_and_log(
                    X_cand=selection.X_cand, Y_cand=Y, tr_indices=selection.tr_indices,
                    batch_size=batch_size, verbose=False)
                switch = state.check_switch_strategy()
                if switch:
                    restart = [True] * n_trust_regions
                restarted = []
                if step + 1 < steps:
                    for region, needed in enumerate(restart):
                        if not needed:
                            continue
                        restarted.append(region)
                        state.TR_index_history[state.TR_index_history == region] = -1
                        center = state.gen_new_restart_design()
                        center_Y = evaluate(center)
                        # Preserve the requested number of acquisition iterations
                        # while accounting separately for observed restart centers.
                        state.max_evals += len(center)
                        state.update(X=center, Y=center_Y,
                                     new_ind=torch.full((len(center),), region, dtype=torch.long))
                        state.log_restart_points(X=center, Y=center_Y)
                        state.initialize_standard(tr_idx=region, restart=True, switch_strategy=switch,
                                                  X_init=center, Y_init=center_Y, X_center=center)
                        state.update_data_across_trs()
                state.update_data_across_trs()
                hv = hypervolume_2d_minimize(Y_records, reference_point)
                history.append({'step': step + 1, 'n_evaluations': len(Y_records),
                                'hypervolume': hv, 'restarted_regions': restarted})
                bar.set_postfix(hv=f'{hv:.5g}')

    X, Y = np.asarray(X_records), np.asarray(Y_records)
    mask = pareto_mask_minimize(Y)
    return {
        'X': X, 'Y': Y, 'pareto_X': X[mask].copy(), 'pareto_Y': Y[mask].copy(),
        'pareto_threshold_sequences': [space.unflatten(row) for row in X[mask]],
        'history': history, 'reference_point': reference_point.copy(),
        'class_order': space.class_keys, 'horizons': dict(space.horizons), 'dimension': space.dimension,
        'seed': seed, 'steps': steps, 'n_initial': n_initial, 'batch_size': batch_size,
        'algorithm': 'MORBO (official pinned implementation)',
        'scalarization_directions': scalarization_directions,
        'objective_convention': '(overhead, negative learning performance), both minimized',
    }


def synthetic_objective(horizon_medians):
    """Shifted two-objective DTLZ2, for an inexpensive dictionary-interface test.

    Returns synthetic cost and negative synthetic performance. These quantities
    are dimensionless test values, not WLAN overhead or calibrated predictions.
    """
    space = ThresholdSpace(horizon_medians)
    if space.dimension < 2:
        raise ValueError('The DTLZ2 smoke test needs at least two threshold coordinates')
    upper = 1. + .25 * (space.dimension - 1)
    shift = upper + .25

    def objective(sequences):
        x = space.flatten(sequences)
        g = 1. + np.sum((x[1:] - .5) ** 2)
        return float(g * np.cos(np.pi * x[0] / 2)), float(g * np.sin(np.pi * x[0] / 2) - shift)

    return objective, np.array([shift, 0.])

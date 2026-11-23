"""qNParEGO on class threshold dictionaries, using BoTorch's published recipe.

Random augmented Chebyshev scalarizations + qNoisyExpectedImprovement, with
sequential greedy selection conditioned on pending members of a batch. This is
the original qNParEGO acquisition, not the distinct qLogNParEGO variant.
"""

import warnings

import numpy as np
import torch
from tqdm import trange

from .morbo_runner import _cpu_rng, _positive_integer
from .threshold_space import ThresholdSpace, hypervolume_2d_minimize, pareto_mask_minimize


def run_qnparego(objective, horizon_medians, *, steps=10, n_initial=16, batch_size=1,
                 num_restarts=4, raw_samples=128, mc_samples=128,
                 reference_point=None, seed=42, fit_maxiter=50, acq_maxiter=100,
                 cpu_threads=1, progress=True, scalarization_directions=None):
    """Minimize dictionary objective (overhead, -performance) with qNParEGO.

    ``steps`` counts acquisition batches AFTER the initial Sobol design; each
    batch has ``batch_size`` independently scalarized, sequentially conditioned
    candidates. A GP is fitted to all previously observed outcomes each step.
    Its likelihood estimates noise; no artificial noise is added to evaluations.

    The maximization convention is confined to the GP/acquisition boundary.
    Hypervolume uses unmodified minimization outcomes and one fixed reference,
    specified by the caller or inferred once from the initial observations.
    The reference is only for reporting, not for the qNParEGO acquisition.
    """
    space = ThresholdSpace(horizon_medians)
    if scalarization_directions is not None:
        scalarization_directions = np.asarray(scalarization_directions, float)
        if (scalarization_directions.ndim != 2 or scalarization_directions.shape[1] != 2
                or not len(scalarization_directions) or not np.isfinite(scalarization_directions).all()
                or np.any(scalarization_directions <= 0)):
            raise ValueError('Scalarization directions must be finite positive objective pairs')
        scalarization_directions = scalarization_directions / scalarization_directions.sum(axis=1, keepdims=True)
    if not callable(objective):
        raise TypeError('objective must be callable')
    steps = _positive_integer(steps, 'steps')
    n_initial = _positive_integer(n_initial, 'n_initial', 2)
    batch_size = _positive_integer(batch_size, 'batch_size')
    num_restarts = _positive_integer(num_restarts, 'num_restarts')
    raw_samples = _positive_integer(raw_samples, 'raw_samples', num_restarts)
    mc_samples = _positive_integer(mc_samples, 'mc_samples')
    fit_maxiter = _positive_integer(fit_maxiter, 'fit_maxiter')
    acq_maxiter = _positive_integer(acq_maxiter, 'acq_maxiter')
    cpu_threads = _positive_integer(cpu_threads, 'cpu_threads')
    seed = _positive_integer(seed, 'seed', 0)
    if seed >= 2**32:
        raise ValueError('seed must be below 2**32')
    if reference_point is not None:
        reference_point = np.asarray(reference_point, dtype=float).copy()
        if reference_point.shape != (2,) or not np.isfinite(reference_point).all():
            raise ValueError('reference_point must be a finite minimization objective pair')
    try:
        from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
        from botorch.acquisition.objective import GenericMCObjective
        from botorch.exceptions.warnings import NumericsWarning
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from botorch.optim.optimize import optimize_acqf_list
        from botorch.sampling.normal import SobolQMCNormalSampler
        from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization
        from botorch.utils.sampling import draw_sobol_samples, sample_simplex
        from gpytorch.mlls import ExactMarginalLogLikelihood
    except ImportError as exc:
        raise ImportError('Install the project optimization extra (pip install -e .[optimization]) in the notebook kernel. '
                          'qNParEGO uses the same BoTorch dependencies; no fallback optimizer is used.') from exc

    X_records, Y_records, weight_history = [], [], []

    def evaluate(X):
        values = []
        for row in X.detach().cpu().numpy():
            result = np.asarray(objective(space.unflatten(row)), dtype=float)
            if result.shape != (2,) or not np.isfinite(result).all():
                raise ValueError('The qNParEGO objective must return two finite minimization values')
            X_records.append(row.copy())
            Y_records.append(result.copy())
            values.append(result)
        # F_surrogate already returns negative performance. Negate BOTH values
        # here to give BoTorch (-overhead, +performance), for maximization.
        return -torch.as_tensor(np.asarray(values), dtype=torch.double, device='cpu')

    with _cpu_rng(seed, cpu_threads):
        bounds = torch.stack((torch.zeros(space.dimension), torch.ones(space.dimension))).double()
        train_X = draw_sobol_samples(bounds=bounds, n=n_initial, q=1, seed=seed).squeeze(1)
        train_Y = evaluate(train_X)
        if reference_point is None:
            initial = np.asarray(Y_records)
            # Same reporting rule as MORBO; freeze it before acquisition starts.
            scale = np.maximum(np.ptp(initial, axis=0), np.maximum(np.abs(initial).max(axis=0), 1.) * .01)
            reference_point = initial.max(axis=0) + .1 * scale
        history = [{'step': 0, 'n_evaluations': len(Y_records),
                    'hypervolume': hypervolume_2d_minimize(Y_records, reference_point)}]
        with trange(steps, desc='qNParEGO', unit='step', disable=not progress) as bar:
            for step in bar:
                model = SingleTaskGP(train_X=train_X, train_Y=train_Y,
                                     outcome_transform=Standardize(m=2))
                mll = ExactMarginalLogLikelihood(model.likelihood, model)
                fit_gpytorch_mll(mll, optimizer_kwargs={'options': {'maxiter': fit_maxiter}})
                with torch.no_grad():
                    predicted_Y = model.posterior(train_X).mean
                acquisitions, batch_weights = [], []
                for member in range(batch_size):
                    stream_seed, sampler_seed = np.random.SeedSequence(
                        [seed, step, member]).generate_state(2).tolist()
                    if scalarization_directions is None:
                        weights = sample_simplex(d=2, n=1, seed=stream_seed,
                                                 dtype=torch.double, device='cpu').squeeze(0)
                    else:
                        index = np.random.default_rng(stream_seed).integers(len(scalarization_directions))
                        weights = torch.as_tensor(scalarization_directions[index], dtype=torch.double, device='cpu')
                    scalarization = GenericMCObjective(get_chebyshev_scalarization(
                        weights=weights, Y=predicted_Y))
                    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]), seed=sampler_seed)
                    # Deliberately retain the requested original qNEI algorithm.
                    # Suppress only its generic recommendation to switch to LogNEI;
                    # optimization warnings and actual numerical failures remain visible.
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', category=NumericsWarning,
                                                message='qNoisyExpectedImprovement has known numerical issues')
                        acquisition = qNoisyExpectedImprovement(
                            model=model, X_baseline=train_X, objective=scalarization,
                            sampler=sampler, prune_baseline=True)
                    acquisitions.append(acquisition)
                    batch_weights.append(weights.detach().numpy().copy())
                candidates, _ = optimize_acqf_list(
                    acq_function_list=acquisitions, bounds=bounds,
                    num_restarts=num_restarts, raw_samples=raw_samples,
                    options={'batch_limit': num_restarts, 'maxiter': acq_maxiter})
                candidates = candidates.detach()
                outcomes = evaluate(candidates)
                train_X = torch.cat((train_X, candidates))
                train_Y = torch.cat((train_Y, outcomes))
                weight_history.append(batch_weights)
                hv = hypervolume_2d_minimize(Y_records, reference_point)
                history.append({'step': step + 1, 'n_evaluations': len(Y_records), 'hypervolume': hv})
                bar.set_postfix(hv=f'{hv:.5g}')

    X, Y = np.asarray(X_records), np.asarray(Y_records)
    mask = pareto_mask_minimize(Y)
    return {
        'X': X, 'Y': Y, 'pareto_X': X[mask].copy(), 'pareto_Y': Y[mask].copy(),
        'pareto_threshold_sequences': [space.unflatten(row) for row in X[mask]],
        'history': history, 'reference_point': reference_point.copy(),
        'scalarization_weights': np.asarray(weight_history),
        'class_order': space.class_keys, 'horizons': dict(space.horizons), 'dimension': space.dimension,
        'seed': seed, 'steps': steps, 'n_initial': n_initial, 'batch_size': batch_size,
        'algorithm': 'qNParEGO (augmented Chebyshev scalarization + qNoisyExpectedImprovement)',
        'scalarization_directions': scalarization_directions,
        'objective_convention': '(overhead, negative learning performance), both minimized',
    }

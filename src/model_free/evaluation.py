"""Common held-out RTS evaluation of recommended threshold sequence sets."""
from copy import deepcopy

import numpy as np
from scipy.stats import qmc
from tqdm import trange

from model_calibration.morbo_runner import _cpu_rng
from model_calibration.threshold_space import ThresholdSpace
from .bandits import unit_directions
from .settings import cached_call
from .xi_environment import XiEnvironment, sr_parameters
from scenario_duration import resolve_simulation_duration


def objective_geometry(prepared):
    """Fixed schedule/payload scales, shared by all methods and checkpoints."""
    scales = sum((prepared['bounds'][key] * horizon
                  for key, horizon in prepared['horizon_medians'].items()), np.zeros(2))
    scales = np.maximum(scales, 1.)
    padding = prepared['options']['evaluation']['reference_padding']
    if not np.isfinite(padding) or padding <= 0:
        raise ValueError('reference_padding must be positive and finite')
    return scales, np.array([(1. + padding) * scales[0], 0.])


def recommended_sequences(space, recommendations, arms, *, count, seed,
                          include_constants=True):
    """Cosmic's fixed Sobol draws mapped uniformly into each recommended set.

    At an unobserved class, use the maximum arm explicitly as a baseline policy.
    Constant rows use quantile-matched choices per class, not a Cartesian product.
    """
    arms = np.asarray(arms, float)
    exponent = int(np.ceil(np.log2(count)))
    draws = qmc.Sobol(space.dimension, scramble=True, seed=seed).random_base2(exponent)[:count]
    values = np.empty_like(draws)
    available, unseen = {}, []
    for key in space.class_keys:
        indices = np.asarray(recommendations[key], int)
        if not len(indices):
            indices = np.array([len(arms)-1])
            if space.horizons[key]:
                unseen.append(key)
        if np.any(indices < 0) or np.any(indices >= len(arms)):
            raise ValueError('A recommended arm index is outside the discretization')
        choices = arms[np.unique(indices)]
        available[key] = choices
        block = space.slices[key]
        values[:, block] = choices[np.minimum((draws[:, block]*len(choices)).astype(int), len(choices)-1)]
    if include_constants:
        width = max(map(len, available.values()))
        rows = []
        for i in range(width):
            rows.append(space.flatten({key: np.full(space.horizons[key],
                choices[min(int((i+.5)/width*len(choices)), len(choices)-1)])
                for key, choices in available.items()}))
        values = np.vstack((rows, values))
    return np.unique(values, axis=0), unseen


def rts_hypervolume(realizations, scales, nadir, *, directions=256):
    """Average objectives BEFORE scalarizing, as in Cosmic Octopi's RTS.

    Only candidates with every prescribed realization finite contribute. No seed
    replacement, finite-subset averaging, moving reference or running-max curve.
    Uses the same positive-unit-direction radial area estimate pi/4 E[length²].
    """
    values = np.asarray(realizations, float)
    scales, nadir = np.asarray(scales, float), np.asarray(nadir, float)
    if values.ndim != 3 or values.shape[2] != 2 or values.shape[1] < 1:
        raise ValueError('Realizations must have shape (candidate, realization, 2)')
    if (scales.shape != (2,) or nadir.shape != (2,) or
            not np.isfinite([scales, nadir]).all() or np.any(scales <= 0)):
        raise ValueError('Supply fixed finite scales and a nadir pair')
    complete = np.isfinite(values).all(axis=(1, 2))
    means = np.full((len(values), 2), np.nan)
    means[complete] = values[complete].mean(axis=1)
    if not complete.any():
        hv = np.nan if len(values) else 0.
    else:
        utilities = np.maximum((nadir-means[complete])/scales, 0.)
        lengths = np.min(utilities[:, None, :] / unit_directions(directions)[None, :, :], axis=2)
        hv = float(np.pi/4 * np.mean(np.max(lengths, axis=0)**2))
    return {'hypervolume': hv, 'mean_objectives': means, 'complete': complete,
            'excluded_candidates': int((~complete).sum())}


class XiOracle:
    """Saved scenario replays with common OU seeds and persistent per-point cache."""
    def __init__(self, prepared, matrices, *, role='evaluation', reward_seeds=None, simulation_duration=None):
        self.prepared, self.matrices, self.role = prepared, deepcopy(matrices), role
        self.space = ThresholdSpace(prepared['horizon_medians'])
        self.options = prepared['options']
        self.reward_seeds = tuple(self.options['evaluation_reward_seeds']
                                 if reward_seeds is None else reward_seeds)
        self.engines = {}
        self.simulation_duration = (None if simulation_duration is None else
                                    resolve_simulation_duration(simulation_duration, float('inf')))
        self.identity = {'prepared': prepared['identity'], 'Xi': self.matrices,
                         'role': role, 'reward_seeds': self.reward_seeds,
                         'horizons': prepared['horizon_medians']}
        if self.simulation_duration is not None:
            self.identity['simulation_duration'] = self.simulation_duration

    def _engine(self, scenario_seed):
        if scenario_seed not in self.engines:
            self.engines[scenario_seed] = XiEnvironment(
                self.prepared['scenarios'][self.role][scenario_seed],
                self.prepared['horizon_medians'],
                sr_parameters(self.prepared['parameters'], self.options),
                self.options['bandit']['threshold_scaling'], seed=self.reward_seeds[0],
                simulation_duration=self.simulation_duration)
        return self.engines[scenario_seed]

    def evaluate(self, vector):
        sequences = self.space.unflatten(vector)
        def calculate():
            values, failures, streams = [], [], []
            with _cpu_rng(self.reward_seeds[0], self.options['cpu_threads']):
                for scenario_seed in self.prepared['scenarios'][self.role]:
                    engine = self._engine(scenario_seed)
                    for seed in self.reward_seeds:
                        streams.append((scenario_seed, seed))
                        try:
                            with np.errstate(over='raise', invalid='raise', divide='raise'):
                                pair = engine.for_seed(seed).objective(sequences, self.matrices)
                            values.append(pair)
                        except (FloatingPointError, OverflowError) as error:
                            values.append([np.nan, np.nan])
                            failures.append({'scenario_seed': scenario_seed, 'reward_seed': seed,
                                             'error': str(error)})
            return {'values': np.asarray(values), 'failures': failures, 'streams': streams}
        result, hit = cached_call(self.prepared['directory']/'Results'/'Xi_rollouts',
                                 dict(self.identity, vector=np.asarray(vector)), calculate)
        return dict(result, cache_hit=hit)

    def evaluate_set(self, vectors, *, progress=True, label='RTS evaluation'):
        vectors = np.asarray(vectors, float).reshape(-1, self.space.dimension)
        records = []
        for i in trange(len(vectors), desc=label, unit='sequence', disable=not progress):
            records.append(self.evaluate(vectors[i]))
        repetitions = len(self.prepared['scenarios'][self.role])*len(self.reward_seeds)
        values = np.asarray([record['values'] for record in records]).reshape(-1, repetitions, 2)
        scales, nadir = objective_geometry(self.prepared)
        summary = rts_hypervolume(values, scales, nadir,
            directions=self.options['evaluation']['hypervolume_directions'])
        return dict(summary, vectors=vectors.copy(), realizations=values,
                    records=records, scales=scales, nadir=nadir)

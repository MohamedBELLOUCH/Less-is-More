"""Experiment 7 orchestration. Imports never launch an experiment."""
from copy import deepcopy

import numpy as np
from tqdm import tqdm, trange

from model_calibration import results_registry
from model_calibration.threshold_space import ThresholdSpace, pareto_mask_minimize
from .bandits import ClassBandits
from .evaluation import XiOracle, objective_geometry, recommended_sequences
from .settings import cached_call, load_settings, _jsonable
from .xi_environment import XiEnvironment, sr_parameters
from scenario_duration import resolve_simulation_duration, simulation_prefix
from experiment_analysis.horizon_selection import count_triggering_events


def check_settings(prepared):
    params, options = load_settings(prepared['parameters_path'])
    if _jsonable((params, options)) != _jsonable((prepared['parameters'], prepared['options'])):
        raise ValueError('The JSON changed: rerun the scenario preparation cell to load compatible scenarios')


def load_matrices(prepared):
    check_settings(prepared)
    path = (prepared['directory']/prepared['options']['xi_registry']).resolve()
    return results_registry.resolve_matrices(results_registry.read_results(path),
                                             prepared['horizon_medians'])


def chronological_snapshots(result, count):
    """Merge independent class streams in scenario/time order, preserving ties.

    Every SR channel can trigger at the same physical instant. A checkpoint
    includes the whole tied group, rather than an arbitrary fraction of it.
    """
    events = sorted(result['selection_history'], key=lambda e:
                    (e['scenario_index'], e['time'], str(e['class'])))
    targets = np.linspace(0, len(events), count+1).astype(int)
    keys = list(result['event_counts'])
    recommendations = {key: np.empty(0, int) for key in keys}
    counts, feedback = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    snapshots, cursor = [], 0
    for checkpoint, target in enumerate(targets):
        while cursor < target or (cursor > 0 and cursor < len(events) and
                (events[cursor]['scenario_index'], events[cursor]['time']) ==
                (events[cursor-1]['scenario_index'], events[cursor-1]['time'])):
            row = events[cursor]
            key = row['class']
            recommendations[key] = row['recommended_arms'].copy()
            counts[key], feedback[key] = row['event_count'], row['feedback_count']
            cursor += 1
        snapshots.append({'checkpoint': checkpoint, 'iteration': cursor,
            'event_counts': dict(counts), 'feedback_counts': dict(feedback),
            'recommended_arms': deepcopy(recommendations)})
    return snapshots


def train_bandits(prepared, algorithm, matrices, *, progress=True, simulation_duration=None):
    """Learn thresholds from Xi feedback only; save/reuse exact complete results."""
    check_settings(prepared)
    duration_options = _duration_options(simulation_duration)
    options = prepared['options']
    def train():
        policy = ClassBandits(algorithm, prepared['training_horizons'], prepared['bounds'],
                              options['bandit'], seed=options['bandit_seed'])
        rollouts = []
        total = sum(policy.horizons.values())
        if simulation_duration is not None:
            available = dict.fromkeys(policy.horizons, 0)
            for scenario in prepared['scenarios']['training'].values():
                for key, count in count_triggering_events(simulation_prefix(scenario, simulation_duration)).items():
                    available[key] += count
            total = sum(min(h, available[key]) for key, h in policy.horizons.items())
        with tqdm(total=total, desc=f'{algorithm} Xi learning',
                  unit='event', disable=not progress) as bar:
            for scenario_seed, scenario in prepared['scenarios']['training'].items():
                remaining = {k: h-policy.counts[k] for k, h in policy.horizons.items()}
                if not any(remaining.values()):
                    break
                # Same exogenous reward stream for UCB and KG; algorithm choices
                # change downloads and Xi features, not the prescribed RNG seed.
                seed = int(np.random.SeedSequence([options['bandit_seed'], scenario_seed]).generate_state(1)[0])
                engine = XiEnvironment(scenario, remaining,
                    sr_parameters(prepared['parameters'], options),
                    options['bandit']['threshold_scaling'], seed=seed, **duration_options)
                rollouts.append(dict(scenario_seed=scenario_seed,
                    **engine.train_policy(policy, matrices, progress_bar=bar,
                                          cpu_threads=options['cpu_threads'])))
        result = policy.finish()
        result['snapshots'] = chronological_snapshots(result, options['checkpoint_count'])
        result['rollouts'] = rollouts
        result['failures'] = [dict(scenario_seed=r['scenario_seed'], **failure)
                              for r in rollouts for failure in r['failures']]
        result.update(duration_options)
        return result
    result, hit = cached_call(prepared['directory']/'Results'/algorithm,
        {'prepared': prepared['identity'], 'Xi': matrices, 'algorithm': algorithm, **duration_options}, train)
    return dict(result, cache_hit=hit)


def _duration_options(simulation_duration):
    if simulation_duration is None:
        return {}
    return {'simulation_duration': resolve_simulation_duration(simulation_duration, float('inf'))}


def run_model_based(prepared, algorithm, matrices, *, progress=True, simulation_duration=None):
    """Existing MORBO/qNParEGO, optimizing training-scenario empirical means.

    Numerically undefined Xi predictions receive a dominated optimization penalty
    to let the search continue. They are flagged and NEVER counted as measured
    Pareto points or held-out hypervolume contributions.
    """
    if algorithm not in ('MORBO', 'qNParEGO'):
        raise ValueError('Choose MORBO or qNParEGO')
    check_settings(prepared)
    duration_options = _duration_options(simulation_duration)
    options = prepared['options']
    def optimize():
        from model_calibration.morbo_runner import run_morbo
        from model_calibration.qnparego_runner import run_qnparego
        settings = options['model_based']
        oracle = XiOracle(prepared, matrices, role='training',
                          reward_seeds=[settings['prediction_seed']], **duration_options)
        scales, nadir = objective_geometry(prepared)
        reference = nadir/scales
        records = []
        def objective(sequences):
            record = oracle.evaluate(oracle.space.flatten(sequences))
            valid = np.isfinite(record['values']).all()
            records.append(dict(valid=bool(valid), **record))
            if len(records) > bar.total:
                bar.total = len(records)  # MORBO can evaluate extra restart centers.
            bar.update(1)
            return record['values'].mean(axis=0)/scales if valid else reference + 1.
        runner = run_morbo if algorithm == 'MORBO' else run_qnparego
        # Display immediately, including the initial design and first trace
        # preparation; do not wait for initialization before showing a bar.
        with tqdm(total=settings['n_initial']+settings['steps'], desc=f'{algorithm} Xi objectives',
                  unit='evaluation', disable=not progress) as bar:
            result = runner(objective, prepared['horizon_medians'],
                steps=settings['steps'], n_initial=settings['n_initial'],
                seed=settings['seed'], fit_maxiter=settings['fit_maxiter'],
                raw_samples=settings['raw_samples'], reference_point=reference,
                cpu_threads=options['cpu_threads'], progress=False)
        result['objective_records'] = records
        result['valid'] = np.asarray([r['valid'] for r in records])
        result['objective_scales'] = scales
        result.update(duration_options)
        return result
    result, hit = cached_call(prepared['directory']/'Results'/algorithm,
        {'prepared': prepared['identity'], 'Xi': matrices, 'algorithm': algorithm, **duration_options}, optimize)
    return dict(result, cache_hit=hit)


def bo_candidates(result, row):
    end = row['n_evaluations']
    valid = result['valid'][:end]
    x, y = result['X'][:end][valid], result['Y'][:end][valid]
    return x[pareto_mask_minimize(y)]


def compare_rts(prepared, matrices, bandit_results, model_based_results, *, progress=True, simulation_duration=None):
    """Reevaluate every recommended set on the SAME held-out scenario/seed design."""
    check_settings(prepared)
    duration_options = _duration_options(simulation_duration)
    oracle = XiOracle(prepared, matrices, **duration_options)
    options = prepared['options']['evaluation']
    rows, evaluations = [], {}
    for name, result in {**bandit_results, **model_based_results}.items():
        snapshots = result['snapshots'] if name in bandit_results else result['history']
        evaluations[name] = []
        for index in trange(len(snapshots), desc=f'{name} held-out RTS', unit='checkpoint',
                            disable=not progress):
            snap = snapshots[index]
            if name in bandit_results:
                vectors, unseen = recommended_sequences(oracle.space, snap['recommended_arms'],
                    result['arms'], count=options['n_sequences'], seed=options['sobol_seed'],
                    include_constants=options['include_constant_sequences'])
                budget = {'class_events': snap['iteration'],
                          'feedback_updates': sum(snap['feedback_counts'].values()),
                          'BO_objective_evaluations': np.nan, 'BO_step': np.nan}
            else:
                vectors, unseen = bo_candidates(result, snap), []
                budget = {'class_events': np.nan, 'feedback_updates': np.nan,
                          'BO_objective_evaluations': snap['n_evaluations'], 'BO_step': snap['step']}
            evaluated = oracle.evaluate_set(vectors, progress=False)
            evaluations[name].append(evaluated)
            rows.append(dict(algorithm=name, checkpoint=index, **budget,
                RTS_hypervolume=evaluated['hypervolume'], candidate_sequences=len(vectors),
                excluded_candidates=evaluated['excluded_candidates'], unseen_classes=unseen,
                failed_realizations=sum(len(r['failures']) for r in evaluated['records'])))
    result = {'rows': rows, 'evaluations': evaluations, 'geometry': objective_geometry(prepared), **duration_options}
    # Individual evaluations already persist atomically, so an interruption can
    # resume without recomputing completed sequence realizations.
    from .settings import atomic_pickle
    import hashlib, json
    signature = hashlib.sha256(json.dumps(_jsonable({'prepared': prepared['identity'],
        'Xi': matrices, **duration_options}), sort_keys=True).encode()).hexdigest()
    atomic_pickle(prepared['directory']/'Results'/'Comparisons'/f'{signature}.pkl', result)
    return result

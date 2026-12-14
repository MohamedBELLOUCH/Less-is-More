"""Experiment 4: Sobol threshold sequences, joint training and figure data."""
from copy import deepcopy
import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

from experiment_cache import _atomic_torch_save, _cache_key
from rl_common import resolve_device
from .coexistence import _progress_stage
from .horizon_selection import count_triggering_events
from .multiclass import load_parameters as load_multiclass_parameters, prepare_training, limit_training_batch, _train
from scenario_duration import simulation_prefix
from threshold_sequences import RAPSOVA_PER_STA_AP, SR_MAX_THRESHOLD
from .transfer_learning import _seeded
from .paper_metrics import LEARNING_PERFORMANCE_DEFINITION
from spatial_reuse_dqn.participation import sr_overhead_scale, sr_participation_enabled, validate_ap_prop


FORMAT_VERSION = 1
FIGURE_TARGETS = (('rapsova', (4, 2)), ('rapsova', (5, 3)),
                  ('rapsova', (8, 3)), ('sr', 38))


def load_parameters(path, training_backend='python', *, ap_prop=None):
    params, seed, controls = load_multiclass_parameters(path, training_backend, ap_prop=ap_prop)
    for name in ('n_sobol_points', 'sobol_seed'):
        value = controls[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < (1 if name == 'n_sobol_points' else 0):
            raise ValueError(f'{name} must be a valid integer')
    if controls['max_steps'] is not None:
        raise ValueError('max_steps must be null; use SIMULATION_DURATION to limit Experiment 4')
    if controls['low_threshold'] != 0 or min(controls['rapsova_high_multiplier'], controls['sr_high_threshold']) <= 0:
        raise ValueError('Threshold domains must start at zero and have positive upper bounds')
    return params, seed, controls


def ensemble_setup(path, simulation_duration=None):
    """Use a single Sobol design across the independent Experiment 4 deployments."""
    from scenario_duration import resolve_simulation_duration
    params, seed, settings = load_parameters(path)
    count = settings['n_scenarios']
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 2:
        raise ValueError('The expected Pareto front needs at least two scenarios.')
    duration = resolve_simulation_duration(simulation_duration, params['simulation_time_horizon'])
    controls = dict(settings, seed=seed, scenario_count=count,
                    tuple_count=settings['n_sobol_points'], simulation_duration=duration)
    return dict(parameters=params, controls=controls)


def ensemble_figure_data(measurements, design, records, setup):
    """Pair measurements by tuple and scenario. Each class has its own reference."""
    from .random_pareto_fronts import compute_fronts
    n = design['n_points']
    seeds = [record['seed'] for record in records]
    if len(set(seeds)) != setup['controls']['scenario_count']:
        raise ValueError('Supply one independent deployment per scenario seed.')
    figures = {}
    for i, (framework, target) in enumerate(FIGURE_TARGETS, 1):
        raw = np.asarray(measurements[target], dtype=float)
        if raw.shape != (n, len(seeds), 2) or not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError(f'Incomplete or invalid simulation measurements for {target}.')
        # Preserve positive raw measurements in bytes. Both plotted objectives are minimized.
        points = raw * np.array([1e-6, -1.])
        reference = points.max(axis=(0, 1))
        fronts = compute_fronts(points, n_points=1024, reference_point=reference,
                                shared_scenarios=True, safety_epsilon=1e-6)
        name = f'figure_4_{i}'
        figures[name] = dict(
            figure_name=name, schema_version=4, framework=framework, target_class=target,
            learning_performance_definition=LEARNING_PERFORMANCE_DEFINITION,
            prediction_only=False, scenario_seeds=seeds, design_digest=design['digest'],
            simulation_parameters=deepcopy(setup['parameters']),
            simulation_duration=setup['controls']['simulation_duration'],
            triggering_events=[counts[target] for counts in design['counts_by_scenario']],
            raw_values=raw, metric_names=('Uplink overhead (bytes)', 'Learning performance'),
            objectives=('Uplink overhead (MB)', 'Negated learning performance'),
            realizations=points, **fronts)
    return figures


def build_sequence_design(scenario, *, n_points=200, seed=2026,
                          rapsova_high_multiplier=RAPSOVA_PER_STA_AP, sr_high_threshold=SR_MAX_THRESHOLD):
    """One joint Sobol point spans every class and every scheduled class event."""
    if isinstance(n_points, bool) or not isinstance(n_points, Integral) or n_points < 1:
        raise ValueError('n_points must be a positive integer')
    for value in (rapsova_high_multiplier, sr_high_threshold):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError('Threshold maxima must be positive and finite')
    counts = count_triggering_events(scenario)
    lengths = {key: max(1, count) for key, count in counts.items()}
    maxima = {key: float(rapsova_high_multiplier * key[0] * key[1]
                        if isinstance(key, tuple) else sr_high_threshold) for key in counts}
    slices, offset = {}, 0
    for key, length in lengths.items():
        slices[key] = (offset, offset + length)
        offset += length
    if offset > qmc.Sobol.MAXDIM:
        raise ValueError(f'The full design has {offset} coordinates, exceeding Sobol limit {qmc.Sobol.MAXDIM}')
    exponent = (n_points - 1).bit_length()
    normalized = qmc.Sobol(d=offset, scramble=True, seed=seed).random_base2(exponent)[:n_points]
    design = {'n_points': int(n_points), 'seed': int(seed), 'dimension': offset,
              'generated_points': 2**exponent, 'classes': tuple(counts), 'event_counts': counts,
              'lengths': lengths, 'maxima': maxima, 'slices': slices, 'normalized': normalized}
    design['digest'] = design_digest(design)
    return design


def design_digest(design):
    metadata = {'seed': design['seed'], 'n_points': design['n_points'],
                'classes': [[str(k), design['event_counts'][k], design['lengths'][k],
                             design['maxima'][k], list(design['slices'][k])] for k in design['classes']]}
    return hashlib.sha256((_cache_key(metadata)).encode() + np.asarray(design['normalized'], dtype='<f8').tobytes()).hexdigest()


def decode_sequence(design, index):
    """Convert normalized coordinates to physical upload thresholds exactly once."""
    if not 0 <= index < design['n_points']:
        raise IndexError('Sobol point index out of range')
    result = {'rapsova': {}, 'sr': {}}
    for key in design['classes']:
        start, stop = design['slices'][key]
        values = design['normalized'][index, start:stop] * design['maxima'][key]
        result['rapsova' if isinstance(key, tuple) else 'sr'][key] = tuple(map(float, values))
    return result


def prepare_sequence_training(scenario, params, seed, design, *, simulation_duration=None):
    if design['digest'] != design_digest(design) or count_triggering_events(scenario) != design['event_counts']:
        raise ValueError('Scenario or Sobol design changed; rerun the design cell')
    batch = prepare_training(scenario, params, seed, simulation_duration=simulation_duration)
    if simulation_duration is None and not np.isclose(batch['times'][-1], params['simulation_time_horizon'], rtol=0., atol=1e-9):
        raise ValueError('Sequence training must cover the full scenario')
    batch['design'] = design
    return batch


def _threshold_audit(result, sequences, counts):
    """Verify one applied entry per scheduled class event, including empty SR rounds."""
    audit = {key: {} for key in counts}
    for row in result['history']:
        if row['scheduled_upload_reached']:
            key, time, value = tuple(row['MDP_class']), row['scheduled_upload_time'], row['upload_threshold']
            if time in audit[key] and audit[key][time] != value:
                raise ValueError('Simultaneous controllers used different class thresholds')
            audit[key][time] = value
    for row in result['sr_federation_events']:
        audit[row['channel']][row['time']] = row['threshold']
    for key, events in audit.items():
        expected = sequences['rapsova' if isinstance(key, tuple) else 'sr'][key][:counts[key]]
        actual = [value for _, value in sorted(events.items())]
        if len(actual) != counts[key] or not np.array_equal(actual, expected):
            raise ValueError(f'Applied threshold sequence differs from the design for class {key}')
    return {key: tuple(sorted(events.items())) for key, events in audit.items()}


def _validate_result(result, batch, sequences):
    if (result['training_steps'] != len(batch['times'])
            or result['training_end_time'] != float(batch['times'][-1])
            or result['threshold_sequences'] != sequences
            or result['simulation_parameters'] != batch['scenario']['simulation_params']
            or result['sr_participation'] != batch['scenario']['sr_participation']
            or result['seed'] != batch['seed']):
        raise ValueError('Incomplete or mismatched sequence training result')
    for framework, mapping in sequences.items():
        metrics = result[f'{framework}_class_metrics']
        if set(metrics) != set(mapping):
            raise ValueError('Missing class metrics')
        for key, record in metrics.items():
            if (not np.isfinite([record['total_overhead_bytes'], record['learning_performance']]).all()
                    or record['total_overhead_bytes'] < 0 or record['learning_performance'] < 0):
                raise ValueError(f'Invalid metrics for class {key}')


def run_sequence_configuration(batch, sequences, *, folder, sr_options, progress=True,
                               simulation_duration=None, compact=False):
    """Cache completed runs as metrics and threshold audits, without huge model histories."""
    batch = limit_training_batch(batch, simulation_duration)
    design = batch['design']
    expected_keys = {'rapsova': {k for k in design['classes'] if isinstance(k, tuple)},
                     'sr': {k for k in design['classes'] if not isinstance(k, tuple)}}
    if set(sequences) != set(expected_keys):
        raise ValueError('Provide sequences for both frameworks')
    canonical, maxima = {}, {}
    for framework, keys in expected_keys.items():
        if set(sequences[framework]) != keys:
            raise ValueError('Provide a sequence for every class')
        canonical[framework], maxima[framework] = {}, {}
        for key in sorted(keys):
            values = np.asarray(sequences[framework][key], dtype=float)
            maximum = design['maxima'][key]
            if (values.shape != (design['lengths'][key],) or not np.isfinite(values).all()
                    or np.any(values < 0) or np.any(values > maximum)):
                raise ValueError(f'Invalid threshold length or bounds for {key}')
            canonical[framework][key] = tuple(map(float, values))
            maxima[framework][key] = maximum
    options = dict(sr_options)
    options.setdefault('record_reward_history', False)
    devices = {'rapsova': str(resolve_device(batch['scenario']['simulation_params'].get('training_device', 'cpu'))),
               'sr': str(resolve_device(options.get('device', 'cpu'))) if sr_participation_enabled(batch['scenario']) else None}
    signature = deepcopy(batch['signature'])
    signature.update(protocol='multiclass_sequences_v1', compact=compact, design_digest=design['digest'],
                     threshold_sequences={f: [[str(k), list(v)] for k, v in values.items()]
                                          for f, values in canonical.items()},
                     sr_options=options, training_devices=devices)
    path = Path(folder) / (_cache_key(signature) + '.pt')
    _progress_stage(progress, 'Checking cache')
    if path.is_file():
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload['format_version'] != FORMAT_VERSION or payload['signature'] != signature:
            raise ValueError(f'Mismatched sequence cache: {path}')
        result = payload['result']
        _validate_result(result, batch, canonical)
        return dict(result, training_cache_hit=True, training_cache_path=str(path))
    _progress_stage(progress, 'Training')
    with _seeded(batch['seed']):
        trained = _train(batch, maxima, options, progress, sequences=canonical)
    actual_counts = count_triggering_events(simulation_prefix(batch['scenario'], trained['training_end_time']))
    audit = _threshold_audit(trained, canonical, actual_counts)
    keep = ('training_steps', 'training_end_time', 'simulation_parameters', 'seed',
            'sr_participation', 'rapsova_class_metrics', 'sr_class_metrics',
            'rapsova_metrics', 'sr_metrics', 'total_overhead_bytes', 'learning_performance',
            'learning_performance_sum', 'learning_performance_count',
            'learning_performance_definition',
            'threshold_sequences', 'thresholds', 'simulation_duration', 'scenario_duration')
    result = {key: trained[key] for key in keep}
    if compact:
        # Keep the class totals and aggregation counts, without duplicating every client history.
        for framework in ('rapsova', 'sr'):
            field = f'{framework}_class_metrics'
            result[field] = {key: {k: v for k, v in metrics.items() if k != 'events'}
                             for key, metrics in result[field].items()}
    result.update(applied_thresholds=audit, training_devices=devices,
                  training_cache_signature=signature, design_digest=design['digest'], triggering_event_counts=actual_counts)
    _validate_result(result, batch, canonical)
    _progress_stage(progress, 'Saving metrics')
    _atomic_torch_save({'format_version': FORMAT_VERSION, 'signature': signature, 'result': result}, path)
    from spatial_reuse_dqn.model_cache import publish_training_sr_model
    publish_training_sr_model(trained, path)
    return dict(result, training_cache_hit=False, training_cache_path=str(path))


def sequence_figure_data(results, design, *, source_scenario_path, scenario_path, prediction_only=False):
    """Four paper learning-performance plots; extrapolate SR overhead by 1/AP_PROP."""
    if len(results) != design['n_points'] or design_digest(design) != design['digest']:
        raise ValueError('Complete the full Sobol design before preparing paper figures')
    first = results[0]
    for index, result in enumerate(results):
        if (result.get('mode') == 'xi_prediction') != prediction_only:
            raise ValueError('TEST changed; rerun the sequence configurations before plotting')
        if result.get('prediction') != first.get('prediction'):
            raise ValueError('Sequence predictions must use the same Xi settings and reward bounds')
        if result.get('learning_performance_definition') != LEARNING_PERFORMANCE_DEFINITION:
            raise ValueError('Learning metric changed; regenerate sequence metrics')
        if (result['threshold_sequences'] != decode_sequence(design, index)
                or result['design_digest'] != design['digest']
                or result['seed'] != first['seed']
                or result['simulation_parameters'] != first['simulation_parameters']
                or result['sr_participation'] != first['sr_participation']
                or result['training_end_time'] != first['training_end_time']
                or result.get('simulation_duration') != first.get('simulation_duration')):
            raise ValueError('Sequence runs must use the same full scenario, time cutoff, seed and AP sample')
    prop = validate_ap_prop(first['sr_participation']['ap_prop'])
    figures = {}
    for number, (framework, target) in enumerate(FIGURE_TARGETS, 1):
        metrics = [r[f'{framework}_class_metrics'][target] for r in results]
        observed = np.array([m['total_overhead_bytes'] for m in metrics], dtype=float)
        performance = np.array([m['learning_performance'] for m in metrics], dtype=float)
        scale = sr_overhead_scale(prop) if framework == 'sr' else 1.
        values = np.column_stack((observed * scale, performance))
        if not np.isfinite(values).all() or np.any(values[:, 0] < 0) or np.any(values[:, 1] < 0):
            raise ValueError('Overhead and learning performance must be finite and nonnegative')
        start, stop = design['slices'][target]
        name = f'figure_4_{number}'
        figures[name] = {'schema_version': 3, 'figure_name': name, 'framework': framework,
            'prediction_only': prediction_only, 'prediction': deepcopy(first.get('prediction')),
            'prediction_reward_limits': [deepcopy(r.get('prediction_reward_limits', {}).get(target)) for r in results],
            'learning_performance_definition': LEARNING_PERFORMANCE_DEFINITION,
            'target_class': target, 'metric_names': ('Uplink overhead (bytes)', 'Learning performance'),
            'raw_values': values, 'observed_overhead_bytes': observed,
            'overhead_scale': scale, 'overhead_rule': 'SR / AP_PROP for AP_PROP > 0; zero SR at 0; RAPSOVA unchanged',
            'sr_participation': deepcopy(first['sr_participation']),
            'threshold_sequences': np.array([r['threshold_sequences'][framework][target] for r in results]),
            'normalized_sequences': design['normalized'][:, start:stop].copy(),
            'threshold_upper_bound': design['maxima'][target],
            'triggering_events': first.get('triggering_event_counts', design['event_counts'])[target],
            'designed_triggering_events': design['event_counts'][target], 'class_metrics': deepcopy(metrics),
            'all_class_design': deepcopy(design), 'run_indices': np.arange(1, len(results) + 1),
            'training_seed': first['seed'], 'training_end_time': first['training_end_time'],
            'simulation_duration': first.get('simulation_duration', first['training_end_time']),
            'scenario_duration': first.get('scenario_duration', first['simulation_parameters']['simulation_time_horizon']),
            'simulation_parameters': deepcopy(first['simulation_parameters']),
            'source_scenario': str(source_scenario_path), 'scenario': str(scenario_path),
            'training_cache_paths': [r['training_cache_path'] for r in results]}
    return figures

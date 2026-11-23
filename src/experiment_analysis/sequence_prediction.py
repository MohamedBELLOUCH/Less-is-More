"""Cached TEST predictions for Experiment 4's full Sobol threshold sequences."""
from copy import deepcopy
import hashlib
from pathlib import Path

import joblib
import numpy as np
import torch

from experiment_cache import _atomic_torch_save, _cache_key
from experiment_pipeline import Predict
from model_calibration.results_registry import class_key
from project_paths import PROJECT_ROOT, source_files, source_name
from scenario_duration import simulation_prefix, resolve_simulation_duration
from .coexistence_prediction import prepare_prediction, _prediction_metadata
from .horizon_selection import count_triggering_events
from .learning_performance import combine_learning_performance, LEARNING_PERFORMANCE_DEFINITION
from .sequence_experiment import design_digest, _threshold_audit


def prepare_sequence_prediction(scenario, params, seed, design, matrix_path, *,
                                sr_options, simulation_duration=None, bound_test_forecasts=True):
    limited = simulation_prefix(scenario, simulation_duration)
    if (design_digest(design) != design['digest']
            or count_triggering_events(limited) != design['event_counts']
            or limited['simulation_params'] != params):
        raise ValueError('Scenario or Sobol design changed; rerun the design cell')
    prepared = prepare_prediction(limited, None, matrix_path, sr_options=sr_options,
        simulation_duration=simulation_duration, bound_test_forecasts=bound_test_forecasts)
    predictor = prepared['predictor']
    if any(predictor.used_events[class_key(key)] != count for key, count in design['event_counts'].items()):
        raise ValueError('Prediction and design must cover the same triggering events')
    sources = source_files(PROJECT_ROOT, ('experiment_pipeline', 'experiment_analysis',
                                         'model_calibration', 'spatial_reuse_dqn'))
    metadata = _prediction_metadata(prepared)
    signature = dict(protocol='test_multiclass_sequences_v1', design_digest=design['digest'],
        scenario_digest=joblib.hash(limited, hash_name='sha1'), seed=int(seed),
        sr_options=deepcopy(sr_options),
        matrix_sha256=prepared['matrix_sha256'], reward_bounds=metadata['reward_bounds'],
        learning_performance_definition=LEARNING_PERFORMANCE_DEFINITION,
        source_digests={source_name(p, PROJECT_ROOT): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        runtime=dict(numpy=np.__version__, torch=str(torch.__version__)))
    prepared.update(design=design, seed=seed, signature=signature)
    return prepared


def predict_sequence_configuration(prepared, sequences, *, folder, progress=True, simulation_duration=None):
    """Replay the literal per-event sequences, with no regression noise or training."""
    design = prepared['design']
    if design_digest(design) != design['digest']:
        raise ValueError('Sobol design changed; rebuild prediction inputs')
    if (simulation_duration is not None
            and resolve_simulation_duration(simulation_duration, prepared['scenario_duration'])
            != prepared['simulation_duration']):
        raise ValueError('Prediction duration changed; rebuild prediction inputs')
    if set(sequences) != {'rapsova', 'sr'}:
        raise ValueError('Supply threshold sequences for both frameworks')
    canonical = {}
    for framework in ('rapsova', 'sr'):
        keys = {k for k in design['classes'] if isinstance(k, tuple) == (framework == 'rapsova')}
        if set(sequences[framework]) != keys:
            raise ValueError('Supply one threshold sequence per configured MDP class')
        canonical[framework] = {}
        for key in sorted(keys):
            values = np.asarray(sequences[framework][key], dtype=float)
            if (values.shape != (design['lengths'][key],) or not np.isfinite(values).all()
                    or np.any(values < 0) or np.any(values > design['maxima'][key])):
                raise ValueError(f'Invalid threshold sequence for {key}')
            canonical[framework][key] = tuple(map(float, values))
    signature = deepcopy(prepared['signature'])
    signature['threshold_sequences'] = {f: [[str(k), list(v)] for k, v in rows.items()]
                                       for f, rows in canonical.items()}
    path = Path(folder) / (_cache_key(signature) + '.pt')
    if path.is_file():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('signature') != signature or saved.get('format_version') != 1:
            raise ValueError(f'Prediction cache mismatch: {path}')
        return dict(saved['result'], training_cache_hit=True, training_cache_path=str(path))
    predictor = prepared['predictor']
    if not predictor._prepared:
        predictor._prepare()
    components, audits, history, sr_events = {}, {}, [], []
    for index, key in enumerate(prepared['classes']):
        name = class_key(key)
        count = design['event_counts'][key]
        metrics = dict(total_overhead_bytes=0, uploaded_updates=0,
                       **combine_learning_performance(()),
                       learning_performance_definition=LEARNING_PERFORMANCE_DEFINITION)
        if count:
            framework = 'rapsova' if isinstance(key, tuple) else 'sr'
            bounds = prepared.get('reward_bounds', {}).get(key)
            options = {} if bounds is None else {'reward_bounds': bounds}
            class_seed = int(np.random.SeedSequence([prepared['seed'], index]).generate_state(1)[0])
            try:
                result = Predict(predictor.prefixes[name], key, prepared['matrices'][name],
                    canonical[framework][key][:count], seed=class_seed,
                    fixed_cca_dbm=prepared['simulation_parameters']['fixed_cca_dbm'],
                    sr_trace=predictor.traces.get(name), simulation_duration=prepared['training_end_time'],
                    progress=progress, test=True, return_details=True, **options)
            except (FloatingPointError, OverflowError) as exc:
                raise FloatingPointError(f'Xi sequence prediction failed for class {key}: {exc}') from exc
            metrics = result['paper_metrics']
            if framework == 'rapsova':
                history.extend(result['history'])
            else:
                sr_events.extend(result['sr_federation_events'])
            if 'prediction_reward_limits' in result:
                audits[key] = result['prediction_reward_limits']
        components[key] = metrics
    applied = _threshold_audit(dict(history=history, sr_federation_events=sr_events),
                               canonical, design['event_counts'])
    result = dict(mode='xi_prediction', seed=prepared['seed'],
        simulation_parameters=deepcopy(prepared['simulation_parameters']),
        sr_participation=deepcopy(prepared['sr_participation']), training_steps=len(prepared['times']),
        training_end_time=prepared['training_end_time'], simulation_duration=prepared['simulation_duration'],
        scenario_duration=prepared['scenario_duration'], threshold_sequences=canonical,
        thresholds={f: {k: design['maxima'][k] for k in rows} for f, rows in canonical.items()},
        design_digest=design['digest'], applied_thresholds=applied,
        triggering_event_counts=deepcopy(design['event_counts']),
        learning_performance_definition=LEARNING_PERFORMANCE_DEFINITION,
        prediction=_prediction_metadata(prepared), prediction_reward_limits=audits,
        total_overhead_bytes=sum(m['total_overhead_bytes'] for m in components.values()),
        **combine_learning_performance(components.values()))
    for framework, keys in canonical.items():
        metrics = {key: components[key] for key in keys}
        result[f'{framework}_class_metrics'] = metrics
        result[f'{framework}_metrics'] = dict(
            total_overhead_bytes=sum(m['total_overhead_bytes'] for m in metrics.values()),
            uploaded_updates=sum(m['uploaded_updates'] for m in metrics.values()),
            **combine_learning_performance(metrics.values()))
    _atomic_torch_save(dict(format_version=1, signature=signature, result=result), path)
    return dict(result, training_cache_hit=False, training_cache_path=str(path))

"""Xi-only Experiment 2/3 comparisons, without training or network evaluation."""
from copy import deepcopy
import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np

from architectures import class_architectures
from experiment_pipeline import Predict
from model_calibration import results_registry
from model_calibration.objective import SurrogateObjective
from response_timing import is_grid_time
from scenario_duration import (simulation_prefix, training_duration_metadata,
                               resolve_simulation_duration)
from simulation import decision_times
from spatial_reuse_dqn.participation import sr_participation_enabled
from .coexistence import arm_key
from .horizon_selection import count_triggering_events
from .paper_metrics import class_paper_metrics
from .learning_performance import TEST_LEARNING_PERFORMANCE_DEFINITION
from .learning_performance import combine_learning_performance


def prepare_prediction(scenario, target, matrix_path, *, sr_options, max_steps=None,
                       simulation_duration=None, bound_test_forecasts=False):
    """Share Xi replay inputs; target=None enables all RAPSOVA classes and SR channels."""
    path = Path(matrix_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Prediction requires the Xi matrix file: {path}')
    matrices = results_registry.read_results(path)
    target = None if target is None else tuple(target)
    params = scenario['simulation_params']
    channel = None if target is None else params['sr_selected_channel']
    r_classes = tuple(class_architectures(params)) if target is None else (target,)
    channels = tuple(params['channel_freqs']) if target is None else (channel,)
    classes = (*r_classes, *channels)
    if type(bound_test_forecasts) is not bool:
        raise ValueError('bound_test_forecasts must be True or False')
    from model_calibration.prediction_limits import test_reward_bounds
    reward_bounds = test_reward_bounds(scenario, classes, sr_options) if bound_test_forecasts else {}
    missing = [results_registry.class_key(key) for key in classes
               if results_registry.class_key(key) not in matrices]
    if missing:
        raise ValueError(f'Xi matrices are missing {missing} in {path}')
    if params['radio_backend'] != 'python':
        raise ValueError('Xi prediction requires the Python scenario backend')
    participation = scenario.get('sr_participation', {})
    same_channels = (set(participation.get('channels', ())) == set(channels)
                     if target is None else participation.get('channel') == channel)
    if (participation.get('ap_prop') != params['sr_ap_prop']
            or not same_channels
            or participation.get('background_cca_dbm') != params['fixed_cca_dbm']):
        raise ValueError('SR participation settings changed; rerun the scenario cell')
    limited = simulation_prefix(scenario, simulation_duration)
    times = decision_times(limited, max_steps)
    end = next((float(t) for t in reversed(times) if is_grid_time(t, params['sr_time_step'])), 0.)
    if end <= 0:
        raise ValueError('Select at least one complete SR slot')
    times = [t for t in times if t <= end]
    prefix = dict(simulation_prefix(limited, end), simulation_params=deepcopy(params))
    # Diagnostic payloads are allocated on CPU; the saved experiment settings stay intact.
    prefix['simulation_params']['training_device'] = 'cpu'
    counts = count_triggering_events(prefix)
    horizons = {key: count if key in classes else 0 for key, count in counts.items()}
    # SR replay uses these diagnostic settings; no calibration is performed.
    sr_params = deepcopy(params)
    sr_params['training_device'] = 'cpu'
    sr_params['calibration'] = dict(
        beta_1=5, beta_2=2, cpu_threads=1, channels=list(channels),
        parameter_pairs=[[params['alpha_1'], params['alpha_7']]],
        Q=params['sr_upload_frequency'],
        **{key: deepcopy(sr_options[key]) for key in (
            'episode_length', 'history_length', 'cca_thresholds_dbm',
            'initial_cca_dbm', 'downlink_fraction', 'agent_config')})
    return dict(
        predictor=SurrogateObjective(prefix, horizons, sr_params, simulation_duration=end),
        matrices={results_registry.class_key(key): deepcopy(matrices[results_registry.class_key(key)])
                  for key in classes},
        matrix_path=str(path), matrix_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        target_class=target, channel=channel, classes=classes, times=times,
        reward_bounds=reward_bounds,
        rapsova_classes=r_classes, channels=channels, simulation_parameters=deepcopy(params),
        sr_participation=deepcopy(participation), training_end_time=end,
        **training_duration_metadata(limited))


def _predict_classes(prepared, thresholds, *, seed, progress, simulation_duration):
    """Replay each class with common seeded streams across threshold configurations."""
    if set(thresholds) != set(prepared['classes']):
        raise ValueError('Supply one threshold for every prepared MDP class')
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError('Prediction seed must be an integer in [0, 2**32)')
    for threshold in thresholds.values():
        if threshold is not None and (isinstance(threshold, (bool, np.bool_)) or not np.isfinite(threshold)):
            raise ValueError('Upload thresholds must be finite')
    if (simulation_duration is not None
            and resolve_simulation_duration(simulation_duration, prepared['scenario_duration'])
            != prepared['simulation_duration']):
        raise ValueError('Prediction duration changed; rebuild the prediction inputs')
    predictor = prepared['predictor']
    if not predictor._prepared:
        predictor._prepare()
    components, details, events = {}, {}, []
    for index, key in enumerate(prepared['classes']):
        threshold = thresholds[key]
        name = results_registry.class_key(key)
        count = predictor.used_events[name]
        metrics = dict(total_overhead_bytes=0, uploaded_updates=0,
                       **combine_learning_performance(()),
                       learning_performance_definition=TEST_LEARNING_PERFORMANCE_DEFINITION)
        if threshold is not None and count:
            class_seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
            limits = prepared.get('reward_bounds', {}).get(key)
            bound_options = {} if limits is None else {'reward_bounds': limits}
            try:
                predicted = Predict(
                    predictor.prefixes[name], key, prepared['matrices'][name],
                    np.full(count, float(threshold)), seed=class_seed,
                    fixed_cca_dbm=prepared['simulation_parameters']['fixed_cca_dbm'],
                    sr_trace=predictor.traces.get(name),
                    simulation_duration=prepared['training_end_time'], progress=progress,
                    return_details=True, test=True, **bound_options)
            except (FloatingPointError, OverflowError) as exc:
                raise FloatingPointError(
                    f'Xi prediction failed for MDP class {key}, threshold {threshold:g}, '
                    f'seed {class_seed}, matrices {prepared["matrix_path"]}: {exc}') from exc
            metrics = class_paper_metrics(predicted)
            details[key] = {field: deepcopy(predicted[field]) for field in (
                'history', 'qdb_quality_history', 'sr_federation_events', 'prediction_reward_limits') if field in predicted}
            if not isinstance(key, tuple):
                events.extend(deepcopy(predicted['sr_federation_events']))
        components[key] = metrics
    return components, details, sorted(events, key=lambda event: (event['time'], event['channel']))


def _prediction_metadata(prepared):
    return {'matrix_path': prepared['matrix_path'], 'matrix_sha256': prepared['matrix_sha256'],
            'Xi': deepcopy(prepared['matrices']), 'regression_noise': False,
            'reward_bounds': {results_registry.class_key(key): list(bounds)
                              for key, bounds in prepared.get('reward_bounds', {}).items()},
            'reward_bounds_method': 'physical episode limits; bounded transitions v1' if prepared.get('reward_bounds') else None,
            'learning_performance_definition': TEST_LEARNING_PERFORMANCE_DEFINITION,
            'reward_history_reference': 'all completed class updates (paper Eqs. 33 and 41)',
            'sr_activity_model': 'full-network max-RSSI association'}


def predict_arm(prepared, rapsova_threshold, sr_threshold, *, seed=42,
                progress=False, simulation_duration=None):
    """Predict enabled objectives with literal thresholds and no regression noise."""
    if prepared['target_class'] is None:
        raise ValueError('Use the multiclass protocol for all-class predictions')
    if rapsova_threshold is None and sr_threshold is None:
        raise ValueError('At least one framework is required')
    target, channel = prepared['target_class'], prepared['channel']
    components, details, events = _predict_classes(
        prepared, {target: rapsova_threshold, channel: sr_threshold},
        seed=seed, progress=progress, simulation_duration=simulation_duration)
    r_metrics, s_metrics = components[target], components[channel]
    enabled_sr = sr_threshold is not None and sr_participation_enabled(prepared)
    return dict(
        mode='xi_prediction', target_class=prepared['target_class'], seed=int(seed),
        thresholds=arm_key(rapsova_threshold, sr_threshold),
        rapsova_enabled=rapsova_threshold is not None, sr_enabled=enabled_sr,
        simulation_parameters=deepcopy(prepared['simulation_parameters']),
        training_end_time=prepared['training_end_time'],
        simulation_duration=prepared['simulation_duration'], scenario_duration=prepared['scenario_duration'],
        sr_participation=deepcopy(prepared['sr_participation']),
        rapsova_metrics=r_metrics, sr_metrics=s_metrics, sr_federation_events=events,
        total_overhead_bytes=r_metrics['total_overhead_bytes'] + s_metrics['total_overhead_bytes'],
        **combine_learning_performance((r_metrics, s_metrics)),
        learning_performance_definition=TEST_LEARNING_PERFORMANCE_DEFINITION,
        training_cache_hit=False, training_cache_path=None,
        training_devices={'rapsova': 'Xi' if rapsova_threshold is not None else None,
                          'sr': 'Xi' if enabled_sr else None},
        prediction_details={framework: details[key] for framework, key in (
            ('rapsova', target), ('sr', channel)) if key in details},
        prediction_reward_limits={key: deepcopy(row['prediction_reward_limits'])
                                  for key, row in details.items() if 'prediction_reward_limits' in row},
        prediction=_prediction_metadata(prepared))


def predict_configuration(prepared, thresholds, *, seed=42,
                          progress=False, simulation_duration=None):
    """Predict one Experiment 3 configuration, retaining every class component."""
    if prepared['target_class'] is not None:
        raise ValueError('Prepare all classes with target=None for multiclass predictions')
    from .multiclass import configuration_frameworks
    enabled = configuration_frameworks(thresholds)
    if (set(thresholds) != {'rapsova', 'sr'}
            or set(thresholds['rapsova']) != set(prepared['rapsova_classes'])
            or set(thresholds['sr']) != set(prepared['channels'])):
        raise ValueError('Represent every class; None disables a framework')
    components, details, events = _predict_classes(
        prepared, {**thresholds['rapsova'], **thresholds['sr']},
        seed=seed, progress=progress, simulation_duration=simulation_duration)
    r_metrics = {key: components[key] for key in prepared['rapsova_classes']}
    s_metrics = {key: components[key] for key in prepared['channels']}
    totals = {framework: {field: sum(metric[field] for metric in metrics.values())
                         for field in ('total_overhead_bytes', 'uploaded_updates')}
              for framework, metrics in (('rapsova', r_metrics), ('sr', s_metrics))}
    for framework, metrics in (('rapsova', r_metrics), ('sr', s_metrics)):
        totals[framework].update(combine_learning_performance(metrics.values()))
    enabled_sr = enabled['sr'] and sr_participation_enabled(prepared)
    return dict(
        mode='xi_prediction', seed=int(seed), thresholds=deepcopy(thresholds),
        target_classes=prepared['rapsova_classes'], rapsova_enabled=enabled['rapsova'],
        sr_enabled=enabled_sr, sr_requested=enabled['sr'],
        simulation_parameters=deepcopy(prepared['simulation_parameters']),
        training_end_time=prepared['training_end_time'],
        simulation_duration=prepared['simulation_duration'], scenario_duration=prepared['scenario_duration'],
        sr_participation=deepcopy(prepared['sr_participation']),
        rapsova_class_metrics=r_metrics, sr_class_metrics=s_metrics,
        rapsova_metrics=totals['rapsova'], sr_metrics=totals['sr'], sr_federation_events=events,
        total_overhead_bytes=sum(metric['total_overhead_bytes'] for metric in components.values()),
        **combine_learning_performance(components.values()),
        learning_performance_definition=TEST_LEARNING_PERFORMANCE_DEFINITION,
        training_cache_hit=False, training_cache_path=None,
        training_devices={'rapsova': 'Xi' if enabled['rapsova'] else None, 'sr': 'Xi' if enabled_sr else None},
        prediction_details=details,
        prediction_reward_limits={key: deepcopy(row['prediction_reward_limits'])
                                  for key, row in details.items() if 'prediction_reward_limits' in row},
        prediction=_prediction_metadata(prepared))


def skipped_evaluation(result):
    """Explicit zero plotting placeholders; no network replay or model inference."""
    if result.get('mode') != 'xi_prediction':
        raise ValueError('Evaluation can only be skipped for Xi prediction results')
    return dict(
        evaluation_skipped=True, evaluation_scope='skipped (Xi prediction)',
        evaluation_backend=None, evaluation_start_time=None, evaluation_end_time=None,
        initial_packet_state=None, evaluation_fixed_cca_dbm=None,
        sr_participation=deepcopy(result['sr_participation']),
        window_mean_throughput_mbps=0., mean_jain_index=0.,
        packet_delivery={'mean_delivered_throughput_per_sta_mbps': 0.})

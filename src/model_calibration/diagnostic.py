"""Compare real single-class RAPSOVA against autonomous Xi reward replay.

Both modes use the existing Strategy 2 gate and shared metrics. Prediction
replays only the exogenous controller schedule; no real-run rewards or weights
enter its state. It does not infer associations or simulate wireless packets.
"""
from copy import deepcopy
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path
from project_paths import PROJECT_ROOT, source_directory, source_name
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import trange

from architectures import class_architectures, make_q_network
from experiment_analysis.single_class import (
    simulate_single_mdp_class, class_upload_times, validate_class_sequence,
)
from experiment_analysis.paper_metrics import class_paper_metrics
from experiment_analysis.learning_performance import MetricRewardBatch
from experiment_analysis.transfer_learning import _seeded
from experiment_cache import load_or_train, training_signature
from simulation import decision_times
from .prediction import simulate_rewards_from_xi
from .rapsova import load_parameters, SCHEMA


def _radio_parameters(params):
    """Calibration environment, with its actual sampled alpha pair applied."""
    result = deepcopy(params)
    calibration = result.pop('calibration')
    pairs = calibration['parameter_pairs']
    if len(pairs) != 1:
        raise ValueError('This diagnostic requires one fixed (alpha_1, alpha_7) pair')
    result['alpha_1'], result['alpha_7'] = pairs[0]
    result.setdefault('reward_mode', 'legacy')
    for key in ('seed', 'simulation_time_horizon', 'sr_enabled', 'sr_time_step',
                'sr_upload_frequency', 'training_device'):
        result.pop(key, None)
    # Lists and tuples describe the same WLAN configuration.
    return json.loads(json.dumps(result))


def load_calibrated_xi(parameters_path, *, target_class=(5, 3), result_directory=None):
    """Read live JSON and a completed, compatible saved Xi; never calibrate."""
    path = Path(parameters_path)
    params = load_parameters(path)
    expected = _radio_parameters(params)
    target = tuple(target_class)
    folders = ([Path(result_directory).expanduser().resolve()] if result_directory is not None
               else [p.parent for p in sorted(
                   (path.parent / 'Results' / f'n{target[0]}_m{target[1]}').glob('*/calibration.npz'),
                   key=lambda p: p.stat().st_mtime_ns, reverse=True)])
    for folder in folders:
        if not (folder / 'metadata.json').is_file() or not (folder / 'calibration.npz').is_file():
            continue
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        if len(meta.get('parameters', {}).get('calibration', {}).get('parameter_pairs', [])) != 1:
            continue
        if (meta.get('schema') != SCHEMA or tuple(meta.get('target_class', ())) != target
                or _radio_parameters(meta['parameters']) != expected
                or meta['parameters']['calibration']['episode_length'] != params['calibration']['episode_length']
                or meta['architecture'] != class_architectures(params)[target]):
            continue
        with np.load(folder / 'calibration.npz', allow_pickle=False) as data:
            xi = data['Xi'].copy()
        if xi.shape != (4, 4) or not np.isfinite(xi).all():
            raise ValueError('The saved Xi must be a finite 4x4 matrix')
        return {'Xi': xi, 'target_class': target, 'metadata': meta,
                'parameters': params, 'result_directory': str(folder),
                'matrix_sha256': hashlib.sha256(xi.tobytes()).hexdigest()}
    raise FileNotFoundError('No completed RAPSOVA Xi matches the selected class, fixed alpha pair, '
                            'WLAN/reward settings and episode length. Select a compatible result '
                            'directory or complete calibration with these settings.')


def diagnostic_parameters(calibration, *, duration=100., seed=1042):
    """Use the calibration WLAN with one fixed CCA and a new scenario seed."""
    if isinstance(duration, bool) or not isinstance(duration, Real) or not np.isfinite(duration) or duration <= 0:
        raise ValueError('duration must be positive finite seconds')
    _validate_seed(seed)
    params = deepcopy(calibration['parameters'])
    pair = params.pop('calibration')['parameter_pairs'][0]
    params.update(alpha_1=pair[0], alpha_7=pair[1], seed=int(seed),
                  simulation_time_horizon=float(duration), radio_backend='python',
                  training_device='cpu', sr_enabled=True,
                  sr_time_step=params['time_step'], sr_upload_frequency=1000)
    return params


def _validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')


def _validate_run(scenario, calibration, threshold, fixed_cca_dbm, seed, *, require_calibration_match=True):
    _validate_seed(seed)
    for name, value in (('threshold', threshold), ('fixed_cca_dbm', fixed_cca_dbm)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f'{name} must be finite')
    if not require_calibration_match:
        return
    if 'Xi' not in calibration:
        raise ValueError('No compatible Xi is selected. Calibrate RAPSOVA with the Experiment 1 settings first.')
    params = deepcopy(scenario['simulation_params'])
    params['calibration'] = calibration['parameters']['calibration']
    if (scenario['simulation_params']['alpha_1'], scenario['simulation_params']['alpha_7']) != tuple(
            params['calibration']['parameter_pairs'][0]):
        raise ValueError('Scenario alpha values differ from the calibrated fixed pair. '
                         'Calibrate Xi with the Experiment 1 settings; do not change the scenario to match an old Xi.')
    if _radio_parameters(params) != _radio_parameters(calibration['parameters']):
        raise ValueError('Scenario WLAN/reward parameters differ from the selected calibration')


def calibration_differences(params, calibration, *, episode_length=100):
    """Describe incompatibilities without changing either scenario or saved Xi."""
    saved = _radio_parameters(calibration['parameters'])
    actual = deepcopy(params)
    actual['calibration'] = {'parameter_pairs': [[params['alpha_1'], params['alpha_7']]]}
    actual = _radio_parameters(actual)
    differences = [{'Parameter': key, 'Experiment 1': actual.get(key), 'Xi calibration': saved.get(key)}
                   for key in sorted(set(actual) | set(saved)) if actual.get(key) != saved.get(key)]
    saved_length = calibration['parameters']['calibration']['episode_length']
    if saved_length != episode_length:
        differences.append({'Parameter': 'episode_length', 'Experiment 1': episode_length,
                            'Xi calibration': saved_length})
    return differences


def _schedule(scenario, calibration, max_steps=None):
    times = decision_times(scenario, max_steps)
    if not times:
        raise ValueError('The diagnostic needs at least one scenario event')
    target = tuple(calibration['target_class'])
    templates = {key: a for key, a in scenario['subcontrollers_agents'].items()
                 if tuple(a.MDP_class) == target}
    instants = {key: [] for key in templates}
    for t in times:
        for key in dict.fromkeys(scenario['decision_times_dict'][t]):
            if key in instants:
                instants[key].append(t)
    lengths = {a.episode_length for a in templates.values()}
    if len(lengths) > 1:
        raise ValueError('Target-class controllers must use the same episode length')
    episode_length = next(iter(lengths), 100)
    return times, templates, {key: ts for key, ts in instants.items() if ts}, episode_length


def schedule_summary(scenario, calibration, *, max_steps=None):
    """Coverage check before either expensive training or stochastic replay."""
    times, templates, visits, length = _schedule(scenario, calibration, max_steps)
    triggers = {templates[k].upload_instant for k, ts in visits.items()
                if templates[k].upload_instant in ts}
    completed_nonempty_times = {templates[k].upload_instant for k, ts in visits.items()
                               if templates[k].upload_instant in ts and len(ts) >= length}
    return {'master_events': len(times), 'target_visits': len(visits),
            'completed_visits': sum(templates[k].upload_instant in ts for k, ts in visits.items()),
            'triggering_events': len(triggers),
            'completed_episodes': sum(len(ts) // length for ts in visits.values()),
            'visits_with_completed_episodes': sum(len(ts) >= length for ts in visits.values()),
            'triggering_events_with_episodes': len(completed_nonempty_times),
            'training_end_time': float(times[-1])}


def _finish(result, return_details, *, test=False):
    result['learning_performance_test'] = bool(test)
    paper = class_paper_metrics(result)
    result['paper_metrics'] = paper
    result['metrics'] = (paper['total_overhead_bytes'], paper['learning_performance'])
    return result if return_details else result['metrics']


def run_real_training(scenario, calibration, threshold=0., *, seed=42,
                      max_steps=None, fixed_cca_dbm=-82., omega=0., progress=True,
                      cache_directory=None, return_details=False, threshold_sequence=None,
                      progress_bar=None, simulation_duration=None):
    """Return (upload overhead in bytes, mean learning performance) using Experiment 1's simulator.

    Keep its reward mode, episode lengths, fixed-CCA radio callback, initialization
    and fallback behavior. No calibration settings override the real scenario.
    An optional caller-owned tqdm progress_bar counts processed master instants;
    it can be displayed before cache lookup/setup, and is never closed here.
    """
    from scenario_duration import simulation_prefix, training_duration_metadata
    from experiment_analysis.single_class import class_upload_times
    original = scenario
    scenario = simulation_prefix(scenario, simulation_duration)
    if threshold_sequence is not None and scenario is not original:
        if len(threshold_sequence) == len(class_upload_times(original, calibration['target_class'], max_steps)):
            threshold_sequence = threshold_sequence[:len(class_upload_times(scenario, calibration['target_class'], max_steps))]
    _validate_run(scenario, calibration, threshold, fixed_cca_dbm, seed,
                  require_calibration_match=False)
    target = tuple(calibration['target_class'])
    if progress_bar is not None:
        steps = len(decision_times(scenario, max_steps))
        if progress_bar.total != steps or progress_bar.n != 0:
            raise ValueError('progress_bar must start at zero with total equal to the processed master steps')
    sequence_options = {}
    if threshold_sequence is not None:
        threshold_sequence = validate_class_sequence(scenario, target, threshold_sequence, max_steps)
        sequence_options['threshold_sequence'] = threshold_sequence
    label = 'threshold sequence' if threshold_sequence is not None else f'threshold={threshold:g}'

    def execute():
        def bar(events):
            if progress_bar is not None:
                progress_bar.set_postfix_str('training', refresh=True)
                for t in events:
                    yield t
                    progress_bar.update(1)  # Advance only after the event completes.
            else:
                for i in trange(len(events), desc=f'Real training, {label}',
                                unit='step', disable=not progress):
                    yield events[i]
        with _seeded(seed):
            result = simulate_single_mdp_class(
                scenario, target, threshold=threshold, omega=omega, horizon=max_steps,
                fixed_cca_dbm=fixed_cca_dbm, seed=seed, progress=bar, **sequence_options)
        if threshold_sequence is not None:
            result.update(threshold=None, threshold_sequence=threshold_sequence)
        result.update(training_duration_metadata(scenario))
        result.update(seed=seed, omega=omega, mode='real',
                      simulation_parameters=deepcopy(scenario['simulation_params']))
        return result

    if cache_directory is None:
        result = execute()
    else:
        signature = training_signature(
            scenario, scenario['simulation_params'], target, threshold=threshold, omega=omega,
            max_steps=max_steps, fixed_cca_dbm=fixed_cca_dbm, seed=seed,
            project_root=PROJECT_ROOT, functions=(run_real_training,))
        if threshold_sequence is not None:
            signature['threshold_sequence'] = threshold_sequence
        signature['diagnostic_sources'] = {
            source_name(p, PROJECT_ROOT): hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in ('model_calibration', 'experiment_analysis')
            for p in sorted(source_directory(PROJECT_ROOT, directory).glob('*.py'))}
        if scenario['simulation_params'].get('radio_backend') == 'ns3':
            from ns3_backend.client import check_runtime, source_fingerprint
            signature['ns3_runtime'] = check_runtime(scenario['simulation_params'])
            signature['ns3_sources'] = source_fingerprint()
        result = load_or_train(signature, cache_directory, execute)
    if progress_bar is not None and result.get('training_cache_hit'):
        progress_bar.set_postfix_str('cached; no retraining', refresh=True)
        progress_bar.update(result['training_steps'])
    return _finish(result, return_details)


def run_xi_prediction(scenario, calibration, threshold=0., *, seed=2042,
                      max_steps=None, fixed_cca_dbm=-82., progress=True, return_details=False,
                      threshold_sequence=None, threshold_callback=None, upload_callback=None,
                      simulation_duration=None, residual_covariance=None, test=False, reward_bounds=None,
                      always_upload=False):
    """Return (upload overhead in bytes, mean learning performance) from autonomous Xi reward replay.

    At a model download, x1 is the maximum reward across all completed class
    updates (paper Eqs. 33 and 41), and x2 is the downloaded model's quality
    (Q_global), initially both zero. Rejected updates contribute to x1 but do
    not change Q_global. Ongoing visits retain their initialization features.
    This extends calibration's always-retained sequence to threshold selection.
    Starts at a time precede all uploads at that same time, as in RAPSOVA.
    All simultaneous candidates compare with the same pre-batch Q_global;
    the highest accepted quality is committed by QDB, as in Strategy 2.
    Optional callbacks select a threshold from completed local reward arrays
    before the gate, then observe accepted flags after commitment. Without them,
    the saved-sequence replay is unchanged.
    """
    from scenario_duration import simulation_prefix, training_duration_metadata
    if type(always_upload) is not bool:
        raise ValueError('always_upload must be True or False')
    original = scenario
    scenario = simulation_prefix(scenario, simulation_duration)
    if threshold_sequence is not None and scenario is not original:
        if len(threshold_sequence) == len(class_upload_times(original, calibration['target_class'], max_steps)):
            threshold_sequence = threshold_sequence[:len(class_upload_times(scenario, calibration['target_class'], max_steps))]
    _validate_run(scenario, calibration, threshold, fixed_cca_dbm, seed)
    if scenario['simulation_params'].get('radio_backend') == 'ns3':
        raise ValueError('Xi diagnostic replay currently requires the Python episode schedule')
    xi = np.asarray(calibration['Xi'], dtype=float)
    if xi.shape != (4, 4) or not np.isfinite(xi).all():
        raise ValueError('Xi must be a finite 4x4 matrix')
    times, templates, visits, length = _schedule(scenario, calibration, max_steps)
    target = tuple(calibration['target_class'])
    thresholds_by_time = {}
    if threshold_sequence is not None:
        threshold_sequence = validate_class_sequence(scenario, target, threshold_sequence, max_steps)
        thresholds_by_time = dict(zip(class_upload_times(scenario, target, max_steps), threshold_sequence))
    label = 'threshold sequence' if threshold_sequence is not None else f'threshold={threshold:g}'
    alpha = calibration['parameters']['calibration']['parameter_pairs'][0]
    starts, finishes = {}, {}
    ordered = sorted(visits, key=lambda k: (templates[k].first_decision_time, k))
    for i, key in enumerate(ordered):
        starts.setdefault(visits[key][0], []).append((key, i))
        if templates[key].upload_instant in visits[key]:
            finishes.setdefault(templates[key].upload_instant, []).append(key)
    event_times = sorted(set(starts) | set(finishes))
    # Count a real model's tensor payload, without training a network.
    with _seeded(seed):
        weights = make_q_network(*target, class_architectures(scenario['simulation_params'])[target]).get_parameters()
    qdb = SimpleNamespace(QDB={target: [(weights, 1.), 0, 0., [0., 0., 0., 0.]]})
    quality, best_completed_reward = 0., 0.
    rows = {}
    prediction_options = {} if residual_covariance is None else {'residual_covariance': residual_covariance}
    from .prediction_limits import limit_audit, record_limits
    if reward_bounds is not None and not test:
        raise ValueError('Bounded diagnostic forecasts are restricted to TEST mode')
    audit = limit_audit(reward_bounds)
    if reward_bounds is not None:
        prediction_options['reward_bounds'] = reward_bounds
    quality_history = [{'time': float(times[0]), 'Q_QDB': 0.}]
    for index in trange(len(event_times), desc=f'Xi prediction, {label}',
                        unit='event', disable=not progress):
        t = event_times[index]
        for key, visit_index in starts.get(t, []):
            episodes = len(visits[key]) // length
            features = np.array([best_completed_reward, quality, *alpha], float)
            if episodes:
                forecast = simulate_rewards_from_xi(xi, features, episodes, n_paths=1,
                    seed=np.random.SeedSequence([seed, visit_index]), **prediction_options)
                rewards = forecast['paths'][0]
                record_limits(audit, forecast, identifier=key, time=float(t), features=features.tolist())
            else:
                rewards = np.empty(0)
            rows[key] = {'identifier': key, 'MDP_class': target, 'X': features,
                'AP_ids': tuple(templates[key].controlled_aps),
                'download_time': t, 'Q_at_download': quality,
                'scheduled_upload_time': templates[key].upload_instant,
                'scheduled_upload_reached': False, 'upload_gate_passed': None,
                'cumulative_rewards': rewards, 'decision_times': np.asarray(visits[key]),
                'episode_end_times': np.asarray(visits[key])[length-1::length],
                'Q_local': float(rewards.mean()) if episodes else 0.,
                'Q_QDB_before_upload': None, 'Q_QDB_after_upload': None,
                'best_completed_reward_at_download': best_completed_reward}
        candidates = finishes.get(t, [])
        before = quality
        current_threshold = thresholds_by_time[t] if candidates and threshold_sequence is not None else threshold
        if candidates and threshold_callback is not None:
            current_threshold = float(threshold_callback(target, t,
                MetricRewardBatch([rows[key]['cumulative_rewards'] for key in candidates],
                    [tuple(templates[key].controlled_aps) for key in candidates]), weights))
            if not np.isfinite(current_threshold):
                raise ValueError('The online threshold must be finite')
        for key in candidates:
            row = rows[key]
            row['scheduled_upload_reached'] = True
            row['Q_QDB_before_upload'] = before
            row['upload_threshold'] = float('-inf') if always_upload else float(current_threshold)
            row['upload_gate_passed'] = always_upload or bool(row['Q_local'] - before > current_threshold)
        for key in candidates:
            row = rows[key]
            # All uploads count, even one superseded by a better simultaneous one.
            if row['upload_gate_passed'] and row['Q_local'] >= quality:
                quality = row['Q_local']
            # Eq. 33 includes completed updates regardless of the upload gate.
            rewards = row['cumulative_rewards']
            if len(rewards):
                best_completed_reward = max(best_completed_reward, float(rewards.max()))
        if candidates:
            if always_upload:
                # Unconditional replacement; concurrent uploads retain the best candidate.
                quality = max(rows[key]['Q_local'] for key in candidates)
            quality_history.append({'time': float(t), 'Q_QDB': quality})
            for key in candidates:
                rows[key]['Q_QDB_after_upload'] = quality
            if upload_callback is not None:
                upload_callback(target, t, [rows[key]['upload_gate_passed'] for key in candidates])
    qdb.QDB[target][2] = quality
    result = {'target_class': target, 'threshold': float(threshold), 'seed': seed,
              'qdb': qdb, 'history': [rows[k] for k in ordered],
              'qdb_quality_history': quality_history,
              'training_steps': len(times), 'training_end_time': float(times[-1]),
              **training_duration_metadata(scenario),
              'uploads': sum(row['upload_gate_passed'] is True for row in rows.values()),
              'mode': 'xi_prediction', 'fixed_cca_dbm': fixed_cca_dbm,
              'always_upload': always_upload,
              'reward_history_reference': 'all completed class updates (paper Eqs. 33 and 41)',
              'calibration_directory': calibration.get('result_directory'),
              'matrix_sha256': calibration.get('matrix_sha256')}
    if audit is not None:
        result['prediction_reward_limits'] = audit
    if threshold_sequence is not None:
        result.update(threshold=None, threshold_sequence=threshold_sequence)
    return _finish(result, return_details, test=test)


def rmspe(reference, predicted):
    """100 sqrt(mean(((predicted-real)/real)**2)); zero references are undefined.

    Report how many pairs were usable. Do not insert an arbitrary epsilon or
    call a zero/zero prediction perfect percentage accuracy.
    """
    real, pred = np.asarray(reference, float), np.asarray(predicted, float)
    if real.shape != pred.shape or not np.isfinite(real).all() or not np.isfinite(pred).all():
        raise ValueError('RMSPE requires matching finite reference and prediction arrays')
    valid = real != 0
    return {'rmspe_percent': float(100*np.sqrt(np.mean(((pred[valid]-real[valid])/real[valid])**2)))
            if np.any(valid) else float('nan'),
            'valid_pairs': int(valid.sum()), 'zero_reference_pairs': int((~valid).sum()),
            'mean_absolute_error': float(np.mean(np.abs(pred-real))) if real.size else float('nan')}

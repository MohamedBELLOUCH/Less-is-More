"""Paper calibration-error experiment: paired, cached real and Xi measurements."""
from copy import deepcopy
import hashlib
import json
from numbers import Integral
from pathlib import Path
import pickle

import joblib
import numpy as np
from scipy.stats import qmc
from tqdm.auto import tqdm

from architectures import class_architectures
from experiment_pipeline import Generate, Simulate, Predict
from model_calibration import rapsova, sr, diagnostic, results_registry
from model_calibration.objective import SurrogateObjective
from model_free.settings import atomic_pickle
from project_paths import PROJECT_ROOT, source_files
from scenario_duration import resolve_simulation_duration, simulation_prefix
from threshold_sequences import maximum_threshold
from .coexistence_scenario import generation_signature, validate_ap_prop
from spatial_reuse_dqn.participation import sr_overhead_scale
from .horizon_selection import count_triggering_events
from .multiclass_scenario import sample_sr_clients
from .sequence_experiment import (decode_sequence, design_digest, prepare_sequence_training,
                                  FIGURE_TARGETS)


CALIBRATION_CLASSES = tuple(target for _, target in FIGURE_TARGETS)


def calibration_classes(setup):
    """Use the complete configured grid for fitting, independently of plot selection."""
    if setup.get('test', {}).get('enabled') or 'calibration' not in setup:
        return CALIBRATION_CLASSES
    config, params = setup['calibration'], setup['parameters']
    classes = config['rapsova']['classes']
    channels = config['sr']['channels']
    rapsova_classes = class_architectures(params) if classes == 'all' else map(tuple, classes)
    sr_channels = params['channel_freqs'] if channels == 'all' else map(int, channels)
    return (*rapsova_classes, *sr_channels)


def load_setup(path, *, simulation_duration=None, evaluation_duration=None,
               scenario_count=None, tuple_count=None, repetitions=None, ap_prop=1.,
               test=False, test_xi_path=None, test_bound_rewards=True):
    """Load one explicit setup; duration controls affect validation, not OU fitting visits."""
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    controls = deepcopy(config['experiment'])
    if simulation_duration is None:
        simulation_duration = controls['simulation_duration']
    if evaluation_duration is None:
        evaluation_duration = controls['evaluation_duration']
    if scenario_count is None:
        scenario_count = controls['scenario_count']
    if tuple_count is None:
        tuple_count = controls['tuple_count']
    if repetitions is None:
        repetitions = controls['repetitions']
    if type(test) is not bool or type(test_bound_rewards) is not bool:
        raise ValueError('TEST and TEST_BOUND_REWARDS must be True or False')
    params = deepcopy(config['simulation_parameters'])
    params['channel_freqs'] = {int(k): v for k, v in params['channel_freqs'].items()}
    params['controller_capacity'] = tuple(params['controller_capacity'])
    params['area_sides'] = tuple(params['area_sides'])
    duration = resolve_simulation_duration(simulation_duration, float('inf'))
    evaluation_duration = resolve_simulation_duration(evaluation_duration, float('inf'))
    if duration != evaluation_duration:
        raise ValueError('Compare Simulate and Predict over the same physical duration')
    for value in (scenario_count, tuple_count, repetitions):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError('Scenario, Sobol-tuple and repetition counts must be positive integers')
    params.update(simulation_time_horizon=duration, sr_ap_prop=validate_ap_prop(ap_prop))
    if params['radio_backend'] != 'python' or params['training_device'] != 'cpu':
        raise ValueError('This calibration comparison uses the shared Python radio on CPU')
    controls.update(simulation_duration=duration, evaluation_duration=evaluation_duration,
                    scenario_count=int(scenario_count), tuple_count=int(tuple_count), repetitions=int(repetitions))
    if not np.isclose(duration / params['sr_time_step'], round(duration / params['sr_time_step'])):
        raise ValueError('Use a duration containing whole SR slots')
    if duration < params['sr_time_step'] * params['sr_upload_frequency']:
        raise ValueError('The comparison must contain at least one complete SR aggregation round')
    if not controls['breadths'] or not controls['depths']:
        raise ValueError('Calibration breadths and depths must each contain at least one value')
    for breadth in controls['breadths']:
        for depth in controls['depths']:
            if (isinstance(breadth, bool) or isinstance(depth, bool)
                    or not isinstance(breadth, Integral) or not isinstance(depth, Integral)
                    or breadth < 1 or depth < 1):
                raise ValueError(f'Invalid calibration pair: breadth={breadth!r}, depth={depth!r}. '
                                 'Both must be positive integers.')
            if depth >= 2 and breadth * depth <= 4:
                raise ValueError(f'Invalid calibration pair: breadth={breadth}, depth={depth}. '
                                 'Fitted pairs require breadth * depth > 4; depth 1 is displayed as N/A.')
    setup = dict(parameters=params, controls=controls, calibration=deepcopy(config['calibration']))
    setup['test'] = dict(enabled=test, bound_rewards=test_bound_rewards if test else False)
    if test:
        if test_xi_path is None:
            raise ValueError('Specify an explicit source matrix file for prediction diagnostics.')
        matrix_path = Path(test_xi_path).resolve()
        if not matrix_path.is_file():
            raise FileNotFoundError(f'TEST requires source Xi matrices: {matrix_path}')
        matrices = results_registry.read_results(matrix_path)
        names = [results_registry.class_key(target) for target in CALIBRATION_CLASSES]
        missing = [name for name in names if name not in matrices]
        if missing:
            raise ValueError(f'TEST source Xi matrices are missing {missing}')
        setup['test'].update(matrix_path=str(matrix_path),
            matrix_sha256=hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
            matrices={name: deepcopy(matrices[name]) for name in names}, regression_noise=False)
    # A changed implementation must not reuse old prediction or figure measurements.
    digest = hashlib.sha256()
    for source in source_files(PROJECT_ROOT, ('model_calibration', 'experiment_analysis', 'spatial_reuse_dqn')):
        digest.update(source.read_bytes())
    setup['source_digest'] = digest.hexdigest()
    available = set(class_architectures(params)) | set(params['channel_freqs'])
    targets = calibration_classes(setup)
    if len(set(targets)) != len(targets) or set(targets) - available:
        raise ValueError('Calibration classes must be unique and supported by the deployment.')
    missing = [target for target in CALIBRATION_CLASSES if target not in targets]
    if missing:
        raise ValueError(f'The paper calibration setup must include the displayed classes: {missing}')
    # Validate fitting at depth >= 2; an explicitly requested depth 1 remains N/A.
    validation_depth = next((depth for depth in controls['depths'] if depth >= 2),
                            max(2, 4 // controls['breadths'][0] + 1))
    for target in targets:
        framework = 'rapsova' if isinstance(target, tuple) else 'sr'
        candidate = calibration_parameters(setup, framework, target, controls['breadths'][0], validation_depth)
        (rapsova if framework == 'rapsova' else sr).validate_parameters(candidate)
    return setup


def seed_for(setup, stage, *indices):
    return int(np.random.SeedSequence([setup['controls']['seed'], stage, *indices]).generate_state(1)[0])


def setup_digest(setup):
    return joblib.hash(setup, hash_name='sha1')


def calibration_parameters(setup, framework, target, breadth, depth):
    params = deepcopy(setup['parameters'])
    settings = deepcopy(setup['calibration'][framework])
    settings.update(beta_1=int(breadth), beta_2=int(depth),
                    parameter_pairs=[[params['alpha_1'], params['alpha_7']]])
    if framework == 'rapsova':
        settings['classes'] = [list(target)]
    else:
        # JSON channel keys are strings; the SR loader deliberately preserves them.
        params['channel_freqs'] = {str(k): v for k, v in params['channel_freqs'].items()}
        settings['channels'] = [str(target)]
        settings.update(Q=params['sr_upload_frequency'])
        for key in ('episode_length', 'history_length', 'cca_thresholds_dbm',
                    'initial_cca_dbm', 'downlink_fraction', 'agent_config'):
            settings[key] = deepcopy(setup['controls']['sr_options'][key])
    params.update(calibration=settings, seed=setup['controls']['calibration_seed'])
    return params


def generate_scenarios(setup, folder, *, progress=True):
    records = []
    params, c = setup['parameters'], setup['controls']
    for index in tqdm(range(c['scenario_count']), desc='Scenarios', disable=not progress):
        seed = seed_for(setup, 1, index)
        scenario, path = Generate(params, seed, (5, 3), Path(folder),
            signature_function=generation_signature, protocol='cached_scenario')
        scenario = sample_sr_clients(scenario, params['sr_ap_prop'], seed, params['fixed_cca_dbm'])
        records.append(dict(index=index, seed=seed, scenario=scenario, path=str(path),
                            scenario_digest=joblib.hash(scenario, hash_name='sha1')))
    return records


def build_design(records, setup):
    """Equation 58: one common Sobol tuple with ceil(mean count), minimum one, per class."""
    c = setup['controls']
    counts = [count_triggering_events(simulation_prefix(r['scenario'], c['simulation_duration'])) for r in records]
    if len(counts) != c['scenario_count'] or any(set(row) != set(counts[0]) for row in counts):
        raise ValueError('Prepare the complete scenario collection with the same class set')
    classes = tuple(counts[0])
    lengths = {k: max(1, int(np.ceil(np.mean([row[k] for row in counts])))) for k in classes}
    maxima = {k: maximum_threshold(k) for k in classes}
    if 'rapsova_high_multiplier' in c:
        maxima = {k: c['rapsova_high_multiplier'] * k[0] * k[1] if isinstance(k, tuple)
                  else c['sr_high_threshold'] for k in classes}
    slices, offset = {}, 0
    for key, length in lengths.items():
        slices[key], offset = (offset, offset+length), offset+length
    if offset > qmc.Sobol.MAXDIM:
        raise ValueError('The common Sobol dimension exceeds the supported limit')
    count = c['tuple_count']
    values = qmc.Sobol(offset, scramble=True, seed=c['sobol_seed']).random_base2((count-1).bit_length())[:count]
    design = dict(classes=classes, lengths=lengths, maxima=maxima, slices=slices,
                  normalized=values, n_points=count, seed=c['sobol_seed'], dimension=offset,
                  counts_by_scenario=counts, setup_digest=setup_digest(setup))
    design['digest'] = joblib.hash(design, hash_name='sha1')
    return design


def comparison_coverage(records, setup):
    """Inspect completed RAPSOVA episodes and repeat-client histories without training."""
    targets = tuple(target for target in calibration_classes(setup) if isinstance(target, tuple))
    rows = []
    for record in records:
        scenario = simulation_prefix(record['scenario'], setup['controls']['simulation_duration'])
        agents = {key: agent for key, agent in scenario['subcontrollers_agents'].items()
                  if tuple(agent.MDP_class) in targets}
        decisions = dict.fromkeys(agents, 0)
        completed = set()
        for time, identifiers in scenario['decision_times_dict'].items():
            for key in set(identifiers):
                if key in agents:
                    decisions[key] += 1
                    if agents[key].upload_instant == time:
                        completed.add(key)
        for target in targets:
            visits = [key for key, agent in agents.items()
                      if tuple(agent.MDP_class) == target and decisions[key]]
            finished = [key for key in visits if key in completed]
            episodes = {key: decisions[key] // agents[key].episode_length for key in finished}
            client_visits = {}
            for key, count in episodes.items():
                if count:
                    client = tuple(sorted(agents[key].controlled_aps))
                    client_visits[client] = client_visits.get(client, 0) + 1
            repeat_clients = sum(count >= 2 for count in client_visits.values())
            total_episodes = sum(episodes.values())
            status = ('No completed episodes' if not total_episodes else
                      'No repeated client visits' if not repeat_clients else 'Reward histories available')
            rows.append({'Scenario': record['index'] + 1, 'Class': str(target),
                         'Visits': len(visits), 'Completed visits': len(finished),
                         'Completed episodes': total_episodes, 'Clients with repeated visits': repeat_clients,
                         'Coverage': status})
    return rows


def scenario_design(scenario, shared, duration):
    """Expand the shared tuple to this scenario; exhausted sequences use the upper bound."""
    counts = count_triggering_events(simulation_prefix(scenario, duration))
    lengths = {k: max(1, counts[k]) for k in shared['classes']}
    blocks, slices, offset = [], {}, 0
    for key, length in lengths.items():
        a, b = shared['slices'][key]
        source = shared['normalized'][:, a:b]
        block = np.ones((shared['n_points'], length))
        retained = min(length, source.shape[1])
        block[:, :retained] = source[:, :retained]
        blocks.append(block)
        slices[key], offset = (offset, offset+length), offset+length
    design = dict(n_points=shared['n_points'], seed=shared['seed'], classes=shared['classes'],
                  event_counts=counts, lengths=lengths, maxima=shared['maxima'], slices=slices,
                  dimension=offset, normalized=np.concatenate(blocks, axis=1))
    design['digest'] = design_digest(design)
    return design


def calibrate_grid(setup, folder, *, progress=True, reference_scenario=None):
    """Sweep all configured classes, preserving completed jobs and failures."""
    if setup.get('test', {}).get('enabled', False):
        from .calibration_prediction import calibrate_grid_from_predictions
        return calibrate_grid_from_predictions(
            setup, folder, reference_scenario=reference_scenario, progress=progress)
    folder = Path(folder)
    c = setup['controls']
    jobs = [(b, d, key) for b in c['breadths'] for d in c['depths'] for key in calibration_classes(setup)]
    calibrated = {(b, d): {} for b in c['breadths'] for d in c['depths']}
    for breadth, depth, key in tqdm(jobs, desc='Calibration models', unit='model', disable=not progress):
        framework = 'rapsova' if isinstance(key, tuple) else 'sr'
        if depth == 1:
            calibrated[breadth, depth][key] = dict(status='invalid', error=(
                'Depth 1 has zero previous-reward features; Xi history coefficients are not identifiable. '
                'Shown as N/A and excluded from model selection.'))
            continue
        if framework == 'sr' and setup['parameters']['sr_ap_prop'] == 0:
            calibrated[breadth, depth][key] = dict(status='SR disabled', error='')
            continue
        params = calibration_parameters(setup, framework, key, breadth, depth)
        identity = joblib.hash(params, hash_name='sha1')
        inputs = folder/'Inputs'/f'{identity}.json'
        inputs.parent.mkdir(parents=True, exist_ok=True)
        inputs.write_text(json.dumps(params, indent=2)+'\n', encoding='utf-8')
        try:
            result = (rapsova if framework == 'rapsova' else sr).run_calibration(
                inputs, output_directory=folder/framework, progress=progress)
            result = result[key if framework == 'rapsova' else str(key)]
            record = {field: deepcopy(result[field]) for field in ('Xi', 'Sigma', 'output_directory')}
            record.update(status='complete', error='')
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            record = dict(status='calibration failed', error=str(error))
        calibrated[breadth, depth][key] = record
        atomic_pickle(folder/f'grid_{setup_digest(setup)}.pkl', calibrated)
    atomic_pickle(folder/f'grid_{setup_digest(setup)}.pkl', calibrated)
    return calibrated


def simulate_references(records, design, setup, folder, *, progress=True):
    """Training references normally; independent source-Xi realizations in TEST."""
    if design['setup_digest'] != setup_digest(setup):
        raise ValueError('Setup changed; rebuild scenarios and the shared Sobol design')
    if setup.get('test', {}).get('enabled', False):
        return predict_comparisons(records, design, None, setup, folder, progress=progress, reference=True)
    c = setup['controls']
    references = {}
    total = len(records)*design['n_points']*c['repetitions']
    with tqdm(total=total, desc='Real comparison runs', unit='run', disable=not progress) as bar:
        for record in records:
            scenario = record['scenario']
            local = scenario_design(scenario, design, c['simulation_duration'])
            base = prepare_sequence_training(scenario, setup['parameters'], seed_for(setup, 2, record['index'], 0, 0),
                                             local, simulation_duration=c['simulation_duration'])
            for index in range(design['n_points']):
                sequences = decode_sequence(local, index)
                for repetition in range(c['repetitions']):
                    key = (record['index'], index, repetition)
                    seed = seed_for(setup, 2, *key)
                    batch = dict(base, seed=seed, signature=dict(base['signature'], seed=seed))
                    result = Simulate(batch, sequences, protocol='multiclass_sequences', folder=folder,
                        sr_options=c['sr_options'], simulation_duration=c['simulation_duration'], progress=False,
                        compact=True)
                    references[key] = {field: result[field] for field in (
                        'training_end_time', 'simulation_duration', 'seed', 'training_cache_path')}
                    references[key]['sr_participation'] = scenario['sr_participation']
                    for framework in ('rapsova', 'sr'):
                        field = f'{framework}_class_metrics'
                        references[key][field] = {
                            target: {k: metric[k] for k in ('total_overhead_bytes', 'learning_performance',
                                'learning_performance_count', 'learning_performance_sum',
                                'learning_performance_definition')}
                            for target, metric in result[field].items()}
                    bar.update(1)
    return references


def _cached(path, identity, calculate):
    signature = joblib.hash(identity, hash_name='sha1')
    path = Path(path)/f'{signature}.pkl'
    if path.is_file():
        with path.open('rb') as stream:
            saved = pickle.load(stream)
        if saved['signature'] != signature:
            raise ValueError('Mismatched prediction cache')
        return saved['result']
    result = calculate()
    atomic_pickle(path, dict(signature=signature, result=result))
    return result


def predict_comparisons(records, design, calibrations, setup, folder, *, progress=True,
                        reference=False, compact=False):
    """Compare fitted Xi with training or independent source-Xi realizations."""
    c, predictions = setup['controls'], {}
    targets, setup_id = calibration_classes(setup), setup_digest(setup)
    test = setup.get('test', {}).get('enabled', False)
    if compact:
        if test or reference:
            raise ValueError('Compact storage requires a Simulate reference and fitted predictions.')
        if [r['index'] for r in records] != list(range(c['scenario_count'])):
            raise ValueError('Prepare all deployments in scenario order before predicting.')
        predictions = dict(format='paired_metrics_v1', values={}, failures={}, targets=targets,
                           setup_id=setup_id, design_digest=design['digest'])
    if reference and not test:
        raise ValueError('Predict references are only used in TEST mode')
    pairs = [(0, 0)] if reference else [(b, d) for b in c['breadths'] for d in c['depths']]
    if reference:
        calibrations = {(0, 0): {
            target: dict(status='complete', error='', Xi=setup['test']['matrices'][results_registry.class_key(target)])
            for target in targets}}
    preparation_depth = next((depth for depth in c['depths'] if depth >= 2),
                             max(2, 4 // c['breadths'][0] + 1))
    total = len(records)*design['n_points']*c['repetitions']*len(pairs)
    with tqdm(total=total, desc='Predict reference runs' if reference else 'Predicted comparison runs',
              unit='run', disable=not progress) as bar:
        for record in records:
            scenario = record['scenario']
            local = scenario_design(scenario, design, c['evaluation_duration'])
            scenario_digest = joblib.hash(scenario, hash_name='sha1')
            sr_params = calibration_parameters(setup, 'sr', 38, c['breadths'][0], preparation_depth)
            horizons = {key: count if key in targets else 0
                        for key, count in local['event_counts'].items()}
            prepared = SurrogateObjective(scenario, horizons, sr_params,
                                           simulation_duration=c['evaluation_duration'])
            prepared._prepare()
            reward_bounds = {}
            if test and setup['test']['bound_rewards']:
                from model_calibration.prediction_limits import test_reward_bounds
                reward_bounds = test_reward_bounds(scenario, targets, c['sr_options'])
            for pair in pairs:
                calibration_id = joblib.hash(calibrations[pair], hash_name='sha1')
                if compact:
                    # Each block holds all tuples and repetitions for a single scenario and fit.
                    signature = joblib.hash((setup_id, design['digest'], local['digest'], scenario_digest,
                                             record['index'], pair, calibration_id), hash_name='sha1')
                    path = Path(folder) / f'block_{signature}.pkl'
                    block_key = (pair, record['index'])
                    shape = (design['n_points'], c['repetitions'], len(targets), 2)
                    if path.is_file():
                        with path.open('rb') as stream:
                            saved = pickle.load(stream)
                        if saved['signature'] != signature or saved['values'].shape != shape:
                            raise ValueError('Mismatched calibration prediction block.')
                        predictions['values'][block_key] = saved['values']
                        predictions['failures'][block_key] = saved['failures']
                        bar.update(shape[0] * shape[1])
                        continue
                    block = np.empty(shape, dtype=float)
                    failures = {}
                for index in range(design['n_points']):
                    sequences = decode_sequence(local, index)
                    for repetition in range(c['repetitions']):
                        key = (record['index'], index, repetition)
                        # Calibration, reference and comparison phases use distinct streams.
                        seed = seed_for(setup, 2 if reference else 3, *key)
                        identity = dict(setup=setup_id, design=design['digest'], scenario=record['seed'],
                                        scenario_digest=scenario_digest, reference=reference,
                                        local_design=local['digest'], key=key, seed=seed,
                                        targets=targets, reward_bounds=reward_bounds,
                                        calibration=calibration_id)
                        def calculate():
                            measured = {}
                            for native in targets:
                                name = results_registry.class_key(native)
                                fit = calibrations[pair][native]
                                if not prepared.used_events[name] and fit['status'] != 'invalid':
                                    measured[native] = dict(metrics=(0., 0.), status='no events', error='')
                                    continue
                                if fit['status'] != 'complete':
                                    measured[native] = dict(metrics=(np.nan, np.nan), status=fit['status'], error=fit['error'])
                                    continue
                                framework = 'rapsova' if isinstance(native, tuple) else 'sr'
                                threshold = sequences[framework][native][:prepared.used_events[name]]
                                class_seed = int(np.random.SeedSequence([seed, design['classes'].index(native)]).generate_state(1)[0])
                                options = {'test': True, 'return_details': True} if test else {'residual_covariance': fit['Sigma']}
                                if native in reward_bounds:
                                    options['reward_bounds'] = reward_bounds[native]
                                try:
                                    result = Predict(prepared.prefixes[name], native, fit['Xi'], threshold,
                                        sr_trace=prepared.traces.get(name), seed=class_seed, progress=False,
                                        simulation_duration=c['evaluation_duration'], **options)
                                    metrics = result['metrics'] if test else result
                                    if not np.isfinite(metrics).all():
                                        raise FloatingPointError('Nonfinite predicted metrics')
                                    measured[native] = dict(metrics=metrics, status='complete', error='')
                                    if test:
                                        measured[native].update(
                                            paper_metrics=deepcopy(result['paper_metrics']),
                                            prediction_reward_limits=deepcopy(result.get('prediction_reward_limits')))
                                except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
                                    measured[native] = dict(metrics=(np.nan, np.nan), status='prediction failed', error=str(error))
                            return measured
                        measured = calculate() if compact else _cached(folder, identity, calculate)
                        if compact:
                            block[index, repetition] = [measured[t]['metrics'] for t in targets]
                            for target, row in measured.items():
                                if row['status'] == 'prediction failed':
                                    failures[index, repetition, target] = row['error']
                        elif reference:
                            run = dict(mode='xi_prediction', seed=seed,
                                training_end_time=c['simulation_duration'], simulation_duration=c['simulation_duration'],
                                sr_participation=deepcopy(scenario['sr_participation']),
                                source_matrix_path=setup['test']['matrix_path'],
                                source_matrix_sha256=setup['test']['matrix_sha256'], regression_noise=False,
                                prediction_reward_limits={native: row.get('prediction_reward_limits')
                                                          for native, row in measured.items()},
                                reference_class_status={native: {'status': row['status'], 'error': row['error']}
                                                        for native, row in measured.items()})
                            for framework in ('rapsova', 'sr'):
                                run[f'{framework}_class_metrics'] = {
                                    native: deepcopy(row.get('paper_metrics', dict(
                                        total_overhead_bytes=row['metrics'][0], learning_performance=row['metrics'][1])))
                                    for native, row in measured.items()
                                    if isinstance(native, tuple) == (framework == 'rapsova')}
                            predictions[key] = run
                        else:
                            predictions[pair, key] = measured
                        bar.update(1)
                if compact:
                    atomic_pickle(path, dict(signature=signature, values=block, failures=failures))
                    predictions['values'][block_key] = block
                    predictions['failures'][block_key] = failures
    return predictions


def error_data(references, predictions, calibrations, design, setup):
    """Component-wise errors for every calibrated class, with zero/missing counts."""
    c = setup['controls']
    keys = [(s, t, r) for s in range(c['scenario_count']) for t in range(c['tuple_count'])
            for r in range(c['repetitions'])]
    if set(references) != set(keys):
        raise ValueError('Complete all reference runs before preparing figures')
    test = setup.get('test', {}).get('enabled', False)
    if any((run.get('mode') == 'xi_prediction') != test for run in references.values()):
        raise ValueError('TEST changed; regenerate the reference and comparison runs')
    pairs = [(b, d) for b in c['breadths'] for d in c['depths']]
    compact = predictions.get('format') == 'paired_metrics_v1'
    if compact:
        if (predictions['setup_id'] != setup_digest(setup) or predictions['design_digest'] != design['digest']
                or predictions['targets'] != calibration_classes(setup)
                or set(predictions['values']) != {(pair, i) for pair in pairs for i in range(c['scenario_count'])}):
            raise ValueError('Incomplete prediction blocks or mismatched calibration setup.')
    elif len(predictions) != len(pairs) * len(keys) or any(
            (pair, key) not in predictions for pair in pairs for key in keys):
        raise ValueError('Complete all prediction jobs before preparing figures')
    if any(r['training_end_time'] != c['simulation_duration'] for r in references.values()):
        raise ValueError('Reference runs must cover the selected comparison duration')
    summaries = {}
    for target in calibration_classes(setup):
        framework = 'rapsova' if isinstance(target, tuple) else 'sr'
        scale = sr_overhead_scale(setup['parameters']['sr_ap_prop']) if framework == 'sr' else 1.
        real = np.array([[references[key][f'{framework}_class_metrics'][target][field]
                          for field in ('total_overhead_bytes', 'learning_performance')] for key in keys], dtype=float)
        observed_real = real.copy()
        real[:, 0] *= scale
        errors = np.full((2, len(c['depths']), len(c['breadths'])), np.nan)
        valid_counts = np.zeros_like(errors, dtype=int)
        records, predicted_arrays, observed_predictions = {}, {}, {}
        for b, d in pairs:
            fit = calibrations[b, d][target]
            if compact:
                column = predictions['targets'].index(target)
                values = np.concatenate([predictions['values'][(b, d), i][:, :, column, :]
                                         for i in range(c['scenario_count'])]).reshape(len(keys), 2)
            else:
                values = np.array([predictions[(b, d), key][target]['metrics'] for key in keys], dtype=float)
            observed_predictions[b, d] = values if scale == 1. else values.copy()
            if scale != 1.:
                values[:, 0] *= scale
            predicted_arrays[b, d] = values
            row = dict(Breadth=b, Depth=d, Status='evaluated', Detail='')
            for component, label in enumerate(('Overhead', 'Learning performance')):
                valid = np.isfinite(real[:, component]) & (real[:, component] != 0)
                valid_counts[component, c['depths'].index(d), c['breadths'].index(b)] = (
                    0 if fit['status'] == 'invalid' else int(valid.sum()))
                if fit['status'] == 'invalid':
                    score = np.nan
                    row.update(Status='invalid', Detail=fit['error'])
                elif not np.isfinite(real[:, component]).all():
                    score = np.nan
                    row.update(Status='prediction failed', Detail='Reference predictions failed; see reference_class_status.')
                elif not valid.any():
                    score = np.nan
                    row['Detail'] = (row['Detail'] + f' {label}: all {len(keys)} reference values are zero; RMSPE is undefined.').strip()
                elif not np.isfinite(values[:, component]).all():
                    score = np.nan
                    row.update(Status='prediction failed', Detail='See per-run prediction status; failed draws are not discarded.')
                else:
                    score = diagnostic.rmspe(real[:, component], values[:, component])['rmspe_percent']
                errors[component, c['depths'].index(d), c['breadths'].index(b)] = score
                row[f'{label} RMSPE (%)'] = score
            scores = [row[f'{label} RMSPE (%)'] for label in ('Overhead', 'Learning performance')]
            row['Combined RMSPE (%)'] = float(np.sqrt(np.mean(np.square(scores)))) if np.isfinite(scores).all() else np.nan
            records[b, d] = row
        summaries[target] = dict(target_class=target, framework=framework,
            prediction_only=test, comparison='Predict against Predict' if test else 'Predict against Simulate',
            failed_reference_counts=(~np.isfinite(real)).sum(axis=0),
            reference_prediction_reward_limits={
                key: deepcopy(references[key].get('prediction_reward_limits', {}).get(target)) for key in keys} if test else {},
            comparison_prediction_reward_limits={
                pair: {key: deepcopy(predictions[pair, key][target].get('prediction_reward_limits'))
                       for key in keys} for pair in pairs} if test else {},
            breadths=list(c['breadths']), depths=list(c['depths']), metric_names=['Uplink overhead', 'Learning performance'],
            rmspe_percent=errors, valid_pair_counts=valid_counts, zero_reference_counts=(real==0).sum(axis=0),
            reference_values=real, predicted_values=predicted_arrays, sample_keys=keys, records=records,
            observed_reference_values=observed_real, observed_predicted_values=observed_predictions,
            comparison_count=len(keys), simulation_duration=c['simulation_duration'], evaluation_duration=c['evaluation_duration'],
            repetitions=c['repetitions'], scenario_count=c['scenario_count'], tuple_count=c['tuple_count'],
            sr_ap_prop=setup['parameters']['sr_ap_prop'], overhead_scale=scale,
            normalization='RMSPE excludes zero references; failed predictions leave the cell undefined.',
            setup=deepcopy(setup), design=deepcopy(design),
            calibrations={pair: calibrations[pair][target] for pair in pairs})
    return summaries


def figure_data(references, predictions, calibrations, design, setup, *, summaries=None):
    """Package the four displayed classes' RMSPE measurements for plotting."""
    if summaries is None:
        summaries = error_data(references, predictions, calibrations, design, setup)
    return {f'figure_5_{i}': dict(summaries[target], figure_name=f'figure_5_{i}')
            for i, (_, target) in enumerate(FIGURE_TARGETS, 1)}


def export_best(figures, path):
    """Save each class's lowest combined RMSPE Xi and its winning grid-point metadata."""
    # Validate existing provenance before replacing any saved coefficients.
    results_registry.read_selection_metadata(path)
    chosen, selections = [], {}
    for data in figures.values():
        records = {(d, b): row for (b, d), row in data['records'].items()}
        matrices = {(d, b): fit['Xi'] for (b, d), fit in data['calibrations'].items() if fit['status']=='complete'}
        result = results_registry.save_best_matrix(data['target_class'], matrices, records, path)
        if result is not None:
            pair = (result['Breadth'], result['Depth'])
            fit, row = data['calibrations'][pair], data['records'][pair]
            selections[data['target_class']] = dict(
                Xi=np.asarray(fit['Xi'], float).tolist(), Sigma=np.asarray(fit['Sigma'], float).tolist(),
                prediction_only=data.get('prediction_only', False),
                comparison=data.get('comparison', 'Predict against Simulate'),
                source_matrix_path=data['setup'].get('test', {}).get('matrix_path'),
                source_matrix_sha256=data['setup'].get('test', {}).get('matrix_sha256'),
                breadth=pair[0], depth=pair[1], framework=data['framework'],
                combined_rmspe_percent=float(row['Combined RMSPE (%)']),
                overhead_rmspe_percent=float(row['Overhead RMSPE (%)']),
                learning_performance_rmspe_percent=float(row['Learning performance RMSPE (%)']),
                selection_criterion='Lowest sqrt((overhead_RMSPE^2 + learning_performance_RMSPE^2) / 2) in the completed sweep',
                tie_breaker='Fewest breadth * depth visits, then smaller breadth and depth',
                calibration_directory=str(fit['output_directory']),
                simulation_duration_s=data['simulation_duration'],
                evaluation_duration_s=data['evaluation_duration'],
                comparison_count=data['comparison_count'], setup_id=setup_digest(data['setup']))
            result['Metadata file'] = str(results_registry.selection_metadata_path(path).resolve())
            chosen.append(result)
    if selections:
        results_registry.save_selection_metadata(selections, path)
    return chosen


def selected_models(setup, registry):
    """Only accept independently selected, current Simulate-based calibration records."""
    records = results_registry.read_selection_metadata(registry)
    setup_id = setup_digest(setup)
    selected = {}
    for key in calibration_classes(setup):
        name = results_registry.class_key(key)
        row = records.get(name, {})
        if (row.get('setup_id') == setup_id and row.get('prediction_only') is False
                and row.get('comparison') == 'Predict against Simulate'
                and np.isfinite(row['combined_rmspe_percent'])):
            selected[name] = row
    return selected


def export_selected_models(setup, registry, folder):
    """Write exactly the selected Xi and residual covariance for each MDP class."""
    selected = selected_models(setup, registry)
    missing = [results_registry.class_key(k) for k in calibration_classes(setup)
               if results_registry.class_key(k) not in selected]
    if missing:
        raise ValueError('Missing current finite calibration results for ' + ', '.join(missing)
                         + '. Check the Experiment 5 coverage and calibration status.')
    folder = Path(folder)
    for field in ('Xi', 'Sigma'):
        results_registry.save_matrices({key: row[field] for key, row in selected.items()},
                                       folder / f'{field}_by_class.json')
    results_registry.save_selection_metadata(selected, folder / 'Xi_by_class.json')
    return selected

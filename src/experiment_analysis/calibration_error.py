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
from .coexistence_scenario import generation_signature, validate_ap_prop
from spatial_reuse_dqn.participation import sr_overhead_scale
from .horizon_selection import count_triggering_events
from .multiclass_scenario import sample_sr_clients
from .sequence_experiment import (decode_sequence, design_digest, prepare_sequence_training,
                                  FIGURE_TARGETS)


CALIBRATION_CLASSES = tuple(target for _, target in FIGURE_TARGETS)


def load_setup(path, *, simulation_duration=200., evaluation_duration=200.,
               scenario_count=5, tuple_count=5, repetitions=5, ap_prop=.5):
    """Load one explicit setup; duration controls affect validation, not OU fitting visits."""
    config = json.loads(Path(path).read_text(encoding='utf-8'))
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
    controls = deepcopy(config['experiment'])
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
    # A changed implementation must not reuse old prediction or figure measurements.
    digest = hashlib.sha256()
    for source in source_files(PROJECT_ROOT, ('model_calibration', 'experiment_analysis', 'spatial_reuse_dqn')):
        digest.update(source.read_bytes())
    setup['source_digest'] = digest.hexdigest()
    available = set(class_architectures(params)) | set(params['channel_freqs'])
    missing = [target for target in CALIBRATION_CLASSES if target not in available]
    if missing:
        raise ValueError(f'The paper calibration setup must include the displayed classes: {missing}')
    # Depth 1 stays in the displayed grid as N/A; validate the actual fitting method at depth >= 2.
    validation_depth = next((depth for depth in controls['depths'] if depth >= 2),
                            max(2, 4 // controls['breadths'][0] + 1))
    for framework, target in FIGURE_TARGETS:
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
        scenario, path = Generate(params, seed, (5, 3), Path(folder)/f'seed_{seed}',
            signature_function=generation_signature, protocol='cached_scenario')
        scenario = sample_sr_clients(scenario, params['sr_ap_prop'], seed, params['fixed_cca_dbm'])
        records.append(dict(index=index, seed=seed, scenario=scenario, path=str(path)))
    return records


def build_design(records, setup):
    """Equation 58: one common Sobol tuple with ceil(mean count), minimum one, per class."""
    c = setup['controls']
    counts = [count_triggering_events(simulation_prefix(r['scenario'], c['simulation_duration'])) for r in records]
    if len(counts) != c['scenario_count'] or any(set(row) != set(counts[0]) for row in counts):
        raise ValueError('Prepare the complete scenario collection with the same class set')
    classes = tuple(counts[0])
    lengths = {k: max(1, int(np.ceil(np.mean([row[k] for row in counts])))) for k in classes}
    maxima = {k: float(15*k[0]*k[1] if isinstance(k, tuple) else 10.) for k in classes}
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


def calibrate_grid(setup, folder, *, progress=True):
    """Sweep only the four displayed classes, preserving completed jobs and failures."""
    folder = Path(folder)
    c = setup['controls']
    jobs = [(b, d, key) for b in c['breadths'] for d in c['depths'] for key in CALIBRATION_CLASSES]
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
    """Train each scenario/tuple/repetition once; results do not depend on Xi or grid pair."""
    if design['setup_digest'] != setup_digest(setup):
        raise ValueError('Setup changed; rebuild scenarios and the shared Sobol design')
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
                        sr_options=c['sr_options'], simulation_duration=c['simulation_duration'], progress=False)
                    references[key] = {field: deepcopy(result[field]) for field in (
                        'rapsova_class_metrics', 'sr_class_metrics', 'training_end_time',
                        'simulation_duration', 'seed', 'training_cache_path', 'sr_participation')}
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


def predict_comparisons(records, design, calibrations, setup, folder, *, progress=True):
    """Predict the four displayed classes independently of real reward histories."""
    c, predictions = setup['controls'], {}
    pairs = [(b, d) for b in c['breadths'] for d in c['depths']]
    preparation_depth = next((depth for depth in c['depths'] if depth >= 2),
                             max(2, 4 // c['breadths'][0] + 1))
    total = len(records)*design['n_points']*c['repetitions']*len(pairs)
    with tqdm(total=total, desc='Predicted comparison runs', unit='run', disable=not progress) as bar:
        for record in records:
            scenario = record['scenario']
            local = scenario_design(scenario, design, c['evaluation_duration'])
            scenario_digest = joblib.hash(scenario, hash_name='sha1')
            sr_params = calibration_parameters(setup, 'sr', 38, c['breadths'][0], preparation_depth)
            # Only prepare displayed classes, retaining full-network max-RSSI activity.
            horizons = {key: length if key in CALIBRATION_CLASSES else 0
                        for key, length in local['lengths'].items()}
            prepared = SurrogateObjective(scenario, horizons, sr_params,
                                           simulation_duration=c['evaluation_duration'])
            prepared._prepare()
            for pair in pairs:
                for index in range(design['n_points']):
                    sequences = decode_sequence(local, index)
                    for repetition in range(c['repetitions']):
                        key = (record['index'], index, repetition)
                        # Shared random numbers across grid pairs; independent from real-training seeds.
                        seed = seed_for(setup, 3, *key)
                        identity = dict(setup=setup_digest(setup), design=design['digest'], scenario=record['seed'],
                                        scenario_digest=scenario_digest,
                                        local_design=local['digest'], key=key, seed=seed,
                                        targets=CALIBRATION_CLASSES,
                                        calibration={target: calibrations[pair][target] for target in CALIBRATION_CLASSES})
                        def calculate():
                            measured = {}
                            for native in CALIBRATION_CLASSES:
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
                                try:
                                    metrics = Predict(prepared.prefixes[name], native, fit['Xi'], threshold,
                                        sr_trace=prepared.traces.get(name), seed=class_seed, progress=False,
                                        residual_covariance=fit['Sigma'], simulation_duration=c['evaluation_duration'])
                                    if not np.isfinite(metrics).all():
                                        raise FloatingPointError('Nonfinite predicted metrics')
                                    measured[native] = dict(metrics=metrics, status='complete', error='')
                                except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
                                    measured[native] = dict(metrics=(np.nan, np.nan), status='prediction failed', error=str(error))
                            return measured
                        predictions[pair, key] = _cached(folder, identity, calculate)
                        bar.update(1)
    return predictions


def error_data(references, predictions, calibrations, design, setup):
    """Component-wise errors for the displayed classes, with zero/missing counts."""
    c = setup['controls']
    keys = [(s, t, r) for s in range(c['scenario_count']) for t in range(c['tuple_count'])
            for r in range(c['repetitions'])]
    if set(references) != set(keys):
        raise ValueError('Complete all real comparison runs before preparing figures')
    pairs = [(b, d) for b in c['breadths'] for d in c['depths']]
    if set(predictions) != {(pair, key) for pair in pairs for key in keys}:
        raise ValueError('Complete all prediction jobs before preparing figures')
    if any(r['training_end_time'] != c['simulation_duration'] for r in references.values()):
        raise ValueError('Reference runs must cover the selected comparison duration')
    summaries = {}
    for target in CALIBRATION_CLASSES:
        framework = 'rapsova' if isinstance(target, tuple) else 'sr'
        scale = sr_overhead_scale(setup['parameters']['sr_ap_prop']) if framework == 'sr' else 1.
        real = np.array([[references[key][f'{framework}_class_metrics'][target][field]
                          for field in ('total_overhead_bytes', 'learning_performance')] for key in keys])
        observed_real = real.copy()
        real[:, 0] *= scale
        errors = np.full((2, len(c['depths']), len(c['breadths'])), np.nan)
        valid_counts = np.zeros_like(errors, dtype=int)
        records, predicted_arrays, observed_predictions = {}, {}, {}
        for b, d in pairs:
            fit = calibrations[b, d][target]
            values = np.array([predictions[(b, d), key][target]['metrics'] for key in keys], dtype=float)
            observed_predictions[b, d] = values.copy()
            values[:, 0] *= scale
            predicted_arrays[b, d] = values
            row = dict(Breadth=b, Depth=d, Status='evaluated', Detail='')
            for component, label in enumerate(('Overhead', 'Learning performance')):
                valid = real[:, component] != 0
                valid_counts[component, c['depths'].index(d), c['breadths'].index(b)] = (
                    0 if fit['status'] == 'invalid' else int(valid.sum()))
                if fit['status'] == 'invalid':
                    score = np.nan
                    row.update(Status='invalid', Detail=fit['error'])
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

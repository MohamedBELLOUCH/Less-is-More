"""Experiment 6: fixed-duration model-based optimization and paper RTS figures."""
from copy import deepcopy
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
from numbers import Integral
from pathlib import Path
import pickle

import joblib
import numpy as np
from scipy.stats import qmc, t as student_t
from tqdm.auto import tqdm

from architectures import class_architectures
from experiment_pipeline import Generate, Predict
from model_calibration.objective import SurrogateObjective
from model_calibration.results_registry import class_key, read_results
from model_calibration.threshold_space import ThresholdSpace
from threshold_sequences import maximum_threshold
from model_calibration.morbo_runner import run_morbo, _cpu_rng
from model_calibration.qnparego_runner import run_qnparego
from model_calibration.nsga2_runner import run_nsga2
from model_free.settings import atomic_pickle
from project_paths import PROJECT_ROOT, source_directory
from scenario_duration import duration_parameters, resolve_simulation_duration
from spatial_reuse_dqn.participation import validate_ap_prop, sr_overhead_scale
from spatial_reuse_dqn.scheduling import validate_sr_parameters
from .coexistence_scenario import generation_signature
from .horizon_selection import count_triggering_events
from .learning_performance import combine_learning_performance, LEARNING_PERFORMANCE_DEFINITION
from .multiclass_scenario import sample_sr_clients


ALPHA_PAIRS = ((.1, .1), (.1, 10.), (10., .1), (10., 10.))
ALGORITHMS = ('MORBO', 'qNParEGO', 'NSGA-II')
VARIANTS = ('sequences', 'constant')


def _digest(value):
    return joblib.hash(value, hash_name='sha1')


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _source_digest():
    # Freeze the relevant implementations once, without rereading them between cells.
    root = source_directory(PROJECT_ROOT)
    names = ['threshold_sequences.py', 'scenario_generation.py', 'response_timing.py', 'architectures.py',
             'experiment_analysis/model_based.py', 'experiment_analysis/paper_metrics.py',
             'experiment_analysis/learning_performance.py',
             'experiment_analysis/horizon_selection.py', 'experiment_analysis/multiclass_scenario.py']
    paths = [root / name for name in names]
    for package in ('model_calibration', 'experiment_pipeline', 'spatial_reuse_dqn'):
        paths.extend((root / package).glob('*.py'))
    paths.extend((PROJECT_ROOT / 'third_party' / 'morbo').glob('*.py'))
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_setup(path, *, simulation_duration=2000., scenario_count=20,
               prediction_repetitions=20, optimization_runs=20, optimization_steps=20,
               reference_tuples=200, ap_prop=1., seed=42, test=False):
    if type(test) is not bool:
        raise ValueError('TEST must be True or False')
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    controls = config.pop('experiment')
    params = duration_parameters(config)
    params['channel_freqs'] = {int(k): v for k, v in params['channel_freqs'].items()}
    params['controller_capacity'] = tuple(params['controller_capacity'])
    params['area_sides'] = tuple(params['area_sides'])
    params['simulation_time_horizon'] = resolve_simulation_duration(simulation_duration, float('inf'))
    params['sr_ap_prop'] = validate_ap_prop(ap_prop)
    if params['radio_backend'] != 'python' or params['training_device'] != 'cpu':
        raise ValueError('This model-based experiment uses the Python prediction schedules on CPU')
    classes = (*class_architectures(params), *params['channel_freqs'])
    validate_sr_parameters(params)
    controls.update(scenario_count=_integer(scenario_count, 'N_SCENARIOS'),
        prediction_repetitions=_integer(prediction_repetitions, 'N_PREDICTION_REPETITIONS'),
        optimization_runs=_integer(optimization_runs, 'N_OPTIMIZATION_RUNS'),
        optimization_steps=_integer(optimization_steps, 'N_OPTIMIZATION_STEPS'),
        reference_tuples=_integer(reference_tuples, 'N_REFERENCE_TUPLES'), seed=_integer(seed, 'SEED', 0))
    if controls['seed'] >= 2**32:
        raise ValueError('SEED must be below 2**32')
    for name, minimum in (('n_initial', 2), ('batch_size', 1), ('cpu_threads', 1), ('directions', 1)):
        controls[name] = _integer(controls[name], name, minimum)
    duration = params['simulation_time_horizon']
    if not np.isclose(duration / params['sr_time_step'], round(duration / params['sr_time_step'])):
        raise ValueError('The duration must contain whole SR slots')
    if duration < params['sr_time_step'] * params['sr_upload_frequency']:
        raise ValueError('Select a duration containing at least one complete SR round')
    setup = dict(parameters=params, controls=controls, classes=classes, alpha_pairs=ALPHA_PAIRS, test=test,
        source_digest=_source_digest(), learning_performance_definition=LEARNING_PERFORMANCE_DEFINITION)
    setup['id'] = _digest(setup)
    return setup


def load_models(setup, xi_path, sigma_path, *, calibration_id=None, test_xi_path=None):
    """Normal: fitted Xi and covariance. TEST: test Xi only, without regression noise."""
    if setup.get('test', False):
        if test_xi_path is None:
            raise ValueError('Specify an explicit matrix file for prediction diagnostics.')
        path = Path(test_xi_path)
        if not path.is_file():
            raise FileNotFoundError(f'TEST requires the Xi matrix file: {path}')
        matrices = read_results(path)
        required = [class_key(key) for key in setup['classes']]
        missing = [key for key in required if key not in matrices]
        if missing:
            raise ValueError('Missing TEST Xi matrices for: ' + ', '.join(missing))
        xi = {key: np.asarray(matrices[key], float) for key in required}
        for key, matrix in xi.items():
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(f'TEST Xi for {key} must be a finite 4-by-4 matrix')
        models = dict(Xi=xi, Sigma={}, xi_path=str(path.resolve()), sigma_path=None,
                      test=True, regression_noise=False)
        models['id'] = _digest(models)
        return models
    xi_path, sigma_path = Path(xi_path), Path(sigma_path)
    missing_files = [str(p) for p in (xi_path, sigma_path) if not p.is_file()]
    if missing_files:
        raise FileNotFoundError('Run Experiment 5/Calibrate_all_MDP_classes.ipynb to export '
            'Xi_by_class.json and Sigma_by_class.json into Calibration matrices. Missing: '
            + ', '.join(missing_files))
    xi, sigma = read_results(xi_path), read_results(sigma_path)
    required = [class_key(key) for key in setup['classes']]
    missing = [key for key in required if key not in xi or key not in sigma]
    if missing:
        raise ValueError('Complete the all-class calibration for: ' + ', '.join(missing))
    if calibration_id is not None:
        from model_calibration.results_registry import read_selection_metadata
        metadata = read_selection_metadata(xi_path)
        for key in required:
            row = metadata.get(key, {})
            if (row.get('setup_id') != calibration_id or row.get('prediction_only') is not False
                    or row.get('comparison') != 'Predict against Simulate'
                    or row.get('Xi') != xi[key] or row.get('Sigma') != sigma[key]):
                raise ValueError(f'No matching measured calibration for {key}. Export the current Experiment 5 matrices.')
    for key in required:
        xi[key], sigma[key] = np.asarray(xi[key], float), np.asarray(sigma[key], float)
        if any(a.shape != (4, 4) or not np.isfinite(a).all() for a in (xi[key], sigma[key])):
            raise ValueError(f'Xi and Sigma for {key} must be finite 4-by-4 matrices')
        if not np.allclose(sigma[key], sigma[key].T) or np.linalg.eigvalsh(sigma[key]).min() < -1e-8:
            raise ValueError(f'Sigma for {key} must be a positive-semidefinite covariance matrix')
    models = dict(Xi={k: xi[k] for k in required}, Sigma={k: sigma[k] for k in required},
                  xi_path=str(xi_path.resolve()), sigma_path=str(sigma_path.resolve()),
                  test=False, regression_noise=True)
    models['id'] = _digest(models)
    return models


def results_directory(setup, experiment_dir):
    mode = 'TEST' if setup.get('test', False) else 'normal'
    return Path(experiment_dir) / 'Results' / 'model_based' / mode / setup['id']


def check_dependencies():
    packages = ('botorch', 'gpytorch', 'pymoo')
    missing = [name for name in packages if find_spec(name) is None]
    if missing:
        raise ImportError('Missing optimization packages: ' + ', '.join(missing)
            + '. From the project root install: python -m pip install -e ".[optimization]"')
    return {name: version(name) for name in packages}


def _seed(setup, stage, *indices):
    return int(np.random.SeedSequence([setup['controls']['seed'], stage, *indices]).generate_state(1)[0])


def _load_cached(path, identity):
    path = Path(path)
    if path.is_file():
        with path.open('rb') as stream:
            saved = pickle.load(stream)
        if saved['identity'] == identity:
            return saved['result']
    return None


def _save_cached(path, identity, result):
    atomic_pickle(path, dict(identity=identity, result=result))
    return result


def prepare_ensemble(setup, pair, scenario_dir, *, stage=1, progress=True):
    """Keep the current ensemble in memory and only the latest scenario on disk."""
    params = deepcopy(setup['parameters'])
    params.update(alpha_1=float(pair[0]), alpha_7=float(pair[1]))
    records = []
    for i in tqdm(range(setup['controls']['scenario_count']), desc=f'Scenarios {pair}',
                  unit='scenario', disable=not progress):
        seed = _seed(setup, stage, i)
        scenario, path = Generate(params, seed, tuple(params['controller_capacity']), scenario_dir,
            signature_function=generation_signature, protocol='cached_scenario')
        scenario = sample_sr_clients(scenario, params['sr_ap_prop'], seed, params['fixed_cca_dbm'],
                                     require_all_channels=False)
        records.append(dict(index=i, seed=seed, scenario=scenario, path=str(path),
                            counts=count_triggering_events(scenario)))
    horizons = {key: max(1, int(np.ceil(np.mean([r['counts'][key] for r in records]))))
                for key in setup['classes']}
    coverage = [dict(mdp_class=str(key), mean_events=float(np.mean([r['counts'][key] for r in records])),
        minimum_events=min(r['counts'][key] for r in records), horizon=horizons[key]) for key in setup['classes']]
    missing = [row['mdp_class'] for row in coverage if row['mean_events'] == 0]
    if missing:
        print('Classes without triggering events in this ensemble:', ', '.join(missing))
    return dict(records=records, parameters=params, horizons=horizons, coverage=coverage, pair=tuple(pair),
        id=_digest((setup['id'], pair, stage, [r['seed'] for r in records], horizons)))


def _sr_parameters(params, options):
    result = deepcopy(params)
    result['calibration'] = dict(beta_1=5, beta_2=2, cpu_threads=1,
        channels=list(params['channel_freqs']), parameter_pairs=[[params['alpha_1'], params['alpha_7']]],
        Q=params['sr_upload_frequency'], **{key: deepcopy(options[key]) for key in
            ('episode_length', 'history_length', 'cca_thresholds_dbm', 'initial_cca_dbm',
             'downlink_fraction', 'agent_config')})
    return result


class ExpectedPredict:
    """Full-duration Predict samples, averaged before any Pareto scalarization."""
    def __init__(self, setup, ensemble, models, folder, *, run_index=0, stage=2):
        if bool(setup.get('test', False)) != bool(models.get('test', False)):
            raise ValueError('Reload the Xi models after changing TEST')
        self.setup, self.ensemble, self.models = setup, ensemble, models
        self.folder = Path(folder)
        self.space = ThresholdSpace(ensemble['horizons'])
        self.engines = {}
        self.run_index, self.stage = run_index, stage
        self.maxima = {key: maximum_threshold(key)
                       for key in setup['classes']}
        self.identity = dict(protocol='paper_model_based_v1', setup=setup['id'],
            ensemble=ensemble['id'], models=models['id'], run_index=run_index, stage=stage)

    def _engine(self, record):
        if record['index'] not in self.engines:
            engine = SurrogateObjective(record['scenario'], record['counts'],
                _sr_parameters(self.ensemble['parameters'], self.setup['controls']['sr_options']),
                simulation_duration=self.ensemble['parameters']['simulation_time_horizon'])
            engine._prepare()
            engine.test_reward_bounds = {}
            if self.setup.get('test', False):
                from model_calibration.prediction_limits import test_reward_bounds
                engine.test_reward_bounds = test_reward_bounds(
                    record['scenario'], self.setup['classes'], self.setup['controls']['sr_options'])
            self.engines[record['index']] = engine
        return self.engines[record['index']]

    def _realization(self, record, sequences, repetition, always_upload):
        engine = self._engine(record)
        metrics, overhead, audits = [], 0., {}
        params = self.ensemble['parameters']
        for index, key in enumerate(self.setup['classes']):
            count = record['counts'][key]
            if not count:
                continue
            name = class_key(key)
            # Exhaustion uses the class maximum; prediction never stops at J_k.
            thresholds = np.full(count, self.maxima[key])
            values = sequences[key] * self.maxima[key]
            used = min(count, len(values))
            thresholds[:used] = values[:used]
            if always_upload:
                thresholds.fill(0.)  # The explicit upload flag bypasses the gate.
            seed = _seed(self.setup, self.stage, self.run_index, record['index'], repetition, index)
            prediction_options = (dict(test=True, reward_bounds=engine.test_reward_bounds[key])
                                  if self.setup.get('test', False)
                                  else dict(residual_covariance=self.models['Sigma'][name]))
            try:
                with np.errstate(over='raise', invalid='raise', divide='raise'):
                    result = Predict(engine.prefixes[name], key, self.models['Xi'][name], thresholds,
                        sr_trace=engine.traces.get(name), seed=seed, progress=False, return_details=True,
                        fixed_cca_dbm=params['fixed_cca_dbm'],
                        simulation_duration=params['simulation_time_horizon'],
                        always_upload=always_upload, **prediction_options)
            except (FloatingPointError, OverflowError) as error:
                raise FloatingPointError(f'Predict failed for class {key}, scenario seed {record["seed"]}, '
                    f'repetition {repetition + 1}: {error}. No realization was replaced or discarded.') from error
            row = result['paper_metrics']
            if 'prediction_reward_limits' in result:
                audits[key] = deepcopy(result['prediction_reward_limits'])
            metrics.append(row)
            overhead += row['total_overhead_bytes'] * (1. if isinstance(key, tuple)
                                                       else sr_overhead_scale(params['sr_ap_prop']))
        performance = combine_learning_performance(metrics)['learning_performance']
        value = np.asarray([overhead, -performance], float)
        if not np.isfinite(value).all():
            raise FloatingPointError('Predict returned nonfinite objectives; no partial average was used')
        return value, audits

    def evaluate(self, sequences, *, always_upload=False):
        vector = self.space.flatten(sequences)
        identity = _digest(dict(self.identity, vector=vector, always_upload=bool(always_upload)))
        path = self.folder / f'{identity}.pkl'
        saved = _load_cached(path, identity)
        if saved is not None:
            return saved
        values, streams, audits = [], [], []
        canonical = self.space.unflatten(vector)
        controls = self.setup['controls']
        with _cpu_rng(_seed(self.setup, self.stage, self.run_index), controls['cpu_threads']):
            for record in self.ensemble['records']:
                for repetition in range(controls['prediction_repetitions']):
                    value, audit = self._realization(record, canonical, repetition, always_upload)
                    values.append(value)
                    audits.append(audit)
                    streams.append((record['seed'], repetition))
        values = np.asarray(values)
        result = dict(mean=values.mean(axis=0), realizations=values, streams=streams,
                      always_upload=always_upload, identity=identity,
                      test=bool(self.setup.get('test', False)),
                      regression_noise=not self.setup.get('test', False), prediction_reward_limits=audits)
        return _save_cached(path, identity, result)

    def __call__(self, sequences):
        return self.evaluate(sequences)['mean']


def unit_directions(count=20):
    count = _integer(count, 'directions')
    angles = np.arange(1, count + 1) * np.pi / (2 * (count + 1))
    return np.column_stack((np.cos(angles), np.sin(angles)))


def rts_hypervolume(mean_objectives, reference, directions=20):
    """Eq. 61 in the original objective units, with Eq. 60's positive directions."""
    points, eta = np.asarray(mean_objectives, float), np.asarray(reference, float)
    if points.size == 0:
        return 0.
    if points.ndim != 2 or points.shape[1] != 2 or eta.shape != (2,) or not np.isfinite([*eta]).all():
        raise ValueError('RTS needs mean objective pairs and a finite reference point')
    if not np.isfinite(points).all():
        raise ValueError('RTS cannot discard failed objective estimates')
    weights = unit_directions(directions)
    lengths = np.min(np.maximum(eta - points, 0.)[:, None, :] / weights[None, :, :], axis=2)
    return float(np.pi / 4 * np.mean(np.max(lengths, axis=0)**2))


def _previous_reference(setup, folder):
    """Use complete compatible Experiment 5 measurements, never a four-class subset."""
    required = {class_key(k) for k in setup['classes']}
    files = sorted(Path(folder).glob('paper_results_*.pkl'), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in files:
        with path.open('rb') as stream:
            saved = pickle.load(stream)
        previous = saved.get('setup', {})
        previous_test = previous.get('test', {})
        is_test = previous_test.get('enabled', False) if isinstance(previous_test, dict) else previous_test
        if is_test:
            continue
        if (previous.get('parameters') != setup['parameters']
                or previous.get('controls', {}).get('sr_options') != setup['controls']['sr_options']):
            continue
        controls = previous.get('controls', {})
        counts = (controls.get('scenario_count'), controls.get('tuple_count'), controls.get('repetitions'))
        expected = (setup['controls']['scenario_count'], setup['controls']['reference_tuples'],
                    setup['controls'].get('simulation_repetitions', setup['controls'].get('prediction_repetitions')))
        if counts != expected or len(saved.get('references', {})) != np.prod(counts):
            continue
        rows = []
        for result in saved.get('references', {}).values():
            components = {class_key(k): v for framework in ('rapsova', 'sr')
                          for k, v in result.get(f'{framework}_class_metrics', {}).items()}
            if not required.issubset(components) or any(
                    'learning_performance_count' not in components[k]
                    or components[k].get('learning_performance_definition') != LEARNING_PERFORMANCE_DEFINITION
                    for k in required):
                rows = []
                break
            overhead = sum(v['total_overhead_bytes'] for v in result['rapsova_class_metrics'].values())
            overhead += sr_overhead_scale(setup['parameters']['sr_ap_prop']) * sum(
                v['total_overhead_bytes'] for v in result['sr_class_metrics'].values())
            rows.append((overhead, combine_learning_performance(components.values())['learning_performance']))
        if rows and np.isfinite(rows).all():
            return dict(point=1.1 * np.max(rows, axis=0), measurements=np.asarray(rows),
                source=str(path.resolve()), rule='1.1 times each maximum observed positive metric',
                origin='Experiment 5 complete all-class Sobol reference measurements')
    return None


def prepare_reference(setup, models, experiment_dir, *, progress=True):
    """Freeze one reference before optimization; cache a fresh Sobol batch if necessary."""
    directory = Path(experiment_dir)
    base = results_directory(setup, directory)
    identity = _digest((setup['id'], models['id'], 'reference_v1'))
    path = base / 'reference.pkl'
    saved = _load_cached(path, identity)
    if saved is not None:
        return saved
    reference = (None if setup.get('test', False) else _previous_reference(
        setup, PROJECT_ROOT / 'Experiment 5' / 'Results' / 'paper_calibration_error'))
    if reference is None:
        print('Preparing a separate TEST Sobol reference batch.' if setup.get('test', False) else
              'No compatible all-class Experiment 5 reference is available; preparing a separate Sobol reference batch.')
        pair = (setup['parameters']['alpha_1'], setup['parameters']['alpha_7'])
        ensemble = prepare_ensemble(setup, pair, directory / 'Scenario', stage=0, progress=progress)
        oracle = ExpectedPredict(setup, ensemble, models, base / 'reference_predictions', stage=3)
        count = setup['controls']['reference_tuples']
        design = qmc.Sobol(d=oracle.space.dimension, scramble=True, seed=_seed(setup, 4)).random_base2(
            (count - 1).bit_length())[:count]
        observations = []
        for row in tqdm(design, desc='Reference Sobol tuples', unit='tuple', disable=not progress):
            values = oracle.evaluate(oracle.space.unflatten(row))['realizations'].copy()
            values[:, 1] *= -1
            observations.append(values)
        measurements = np.concatenate(observations)
        reference = dict(point=1.1 * measurements.max(axis=0), measurements=measurements,
            source='Dedicated all-class Sobol batch', origin='Experiment 6 reference preparation',
            rule='1.1 times each maximum observed positive metric', normalized_sobol=design,
            horizons=ensemble['horizons'], coverage=ensemble['coverage'],
            scenario_seeds=[r['seed'] for r in ensemble['records']])
    reference.update(setup_id=setup['id'], models_id=models['id'], identity=identity,
        test=bool(setup.get('test', False)),
        objective_convention='(overhead, negative pooled mean learning performance)',
        reference_note='The second reference coordinate is +1.1 max(performance), as stated in the paper.')
    return _save_cached(path, identity, reference)


def run_experiment(setup, models, reference, experiment_dir, *, progress=True):
    """Run each case in turn, retaining completed runs and per-point prediction caches."""
    dependencies = check_dependencies()
    if reference['setup_id'] != setup['id'] or reference['models_id'] != models['id']:
        raise ValueError('Reference point belongs to a different setup or calibration registry')
    directory = Path(experiment_dir)
    base = results_directory(setup, directory)
    controls, cases = setup['controls'], []
    for case_index, pair in enumerate(ALPHA_PAIRS):
        case_dir = base / f'alpha_{pair[0]:g}_{pair[1]:g}'
        identity = _digest((setup['id'], models['id'], reference['identity'], dependencies, pair))
        cached_case = _load_cached(case_dir / 'case.pkl', identity)
        if cached_case is not None:
            print('Loaded completed case:', pair)
            cases.append(cached_case)
            continue
        ensemble = prepare_ensemble(setup, pair, directory / 'Scenario', progress=progress)
        result = dict(pair=pair, horizons=ensemble['horizons'], coverage=ensemble['coverage'],
                      scenario_seeds=[r['seed'] for r in ensemble['records']], runs=[], always_upload=[])
        shared_engines = {}
        for run in tqdm(range(controls['optimization_runs']), desc=f'Optimizer repetitions {pair}',
                        unit='run', disable=not progress):
            oracle = ExpectedPredict(setup, ensemble, models, base / 'predictions', run_index=run)
            oracle.engines = shared_engines
            zeros = oracle.space.unflatten(np.zeros(oracle.space.dimension))
            always = oracle.evaluate(zeros, always_upload=True)
            result['always_upload'].append(dict(run=run, mean=always['mean'],
                hypervolume=rts_hypervolume([always['mean']], reference['point'], controls['directions'])))
            for variant in VARIANTS:
                horizons = ensemble['horizons'] if variant == 'sequences' else dict.fromkeys(ensemble['horizons'], 1)
                def objective(sequences):
                    if variant == 'constant':
                        sequences = {key: np.full(ensemble['horizons'][key], values[0])
                                     for key, values in sequences.items()}
                    return oracle(sequences)
                for algorithm in ALGORITHMS:
                    run_identity = _digest((identity, run, variant, algorithm))
                    path = case_dir / f'{variant}_{algorithm}_{run:03d}.pkl'
                    saved = _load_cached(path, run_identity)
                    if saved is None:
                        seed = _seed(setup, 5, case_index, run)
                        common = dict(steps=controls['optimization_steps'], n_initial=controls['n_initial'],
                            batch_size=controls['batch_size'], reference_point=reference['point'], seed=seed, progress=progress)
                        if algorithm == 'MORBO':
                            saved = run_morbo(objective, horizons, cpu_threads=controls['cpu_threads'],
                                scalarization_directions=unit_directions(controls['directions']),
                                **controls['morbo'], **common)
                        elif algorithm == 'qNParEGO':
                            saved = run_qnparego(objective, horizons, cpu_threads=controls['cpu_threads'],
                                scalarization_directions=unit_directions(controls['directions']),
                                **controls['qnparego'], **common)
                        else:
                            saved = run_nsga2(objective, horizons, **common)
                        saved.update(run=run, variant=variant, method=algorithm, setup_id=setup['id'])
                        for row in saved['history']:
                            row['rts_hypervolume'] = rts_hypervolume(
                                saved['Y'][:row['n_evaluations']], reference['point'], controls['directions'])
                        _save_cached(path, run_identity, saved)
                    result['runs'].append(saved)
        cases.append(_save_cached(case_dir / 'case.pkl', identity, result))
        # A completed case stores measurements, not scenario objects.
        del oracle, ensemble, shared_engines
    output = dict(setup=setup, models=models, reference=reference, cases=cases, dependencies=dependencies)
    atomic_pickle(base / 'results.pkl', output)
    return output


def figure_data(results, *, algorithms=ALGORITHMS, experiment_number=6):
    """Eight square paper panels and two horizontal four-panel compositions."""
    controls = results['setup']['controls']
    steps = np.arange(controls['optimization_steps'] + 1)
    figures = {}

    def curve(samples, label, method):
        samples = np.asarray(samples, float)
        if samples.shape != (controls['optimization_runs'], len(steps)) or not np.isfinite(samples).all():
            raise ValueError('Complete all optimizer repetitions before building the figure dictionaries')
        half_width = (student_t.ppf(.975, len(samples) - 1) * samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
                      if len(samples) > 1 else np.zeros(len(steps)))
        return dict(label=label, method=method, samples=samples, mean=samples.mean(axis=0), ci95=half_width)

    for variant_index, variant in enumerate(VARIANTS):
        for index, case in enumerate(results['cases']):
            curves = []
            for algorithm in algorithms:
                runs = sorted((r for r in case['runs'] if r['variant'] == variant and r['method'] == algorithm),
                              key=lambda r: r['run'])
                samples = [[row['rts_hypervolume'] for row in r['history']] for r in runs]
                curves.append(curve(samples, algorithm, algorithm))
            if variant == 'constant':
                curves.append(curve([np.full(len(steps), row['hypervolume']) for row in case['always_upload']],
                                    'Always upload', 'Always upload'))
            name = f'figure_{experiment_number}_{variant_index * 4 + index + 1}'
            figures[name] = dict(schema_version=1, name=name, alpha_pair=case['pair'], variant=variant,
                test=bool(results['setup'].get('test', False)),
                steps=steps.copy(), curves=curves, reference=deepcopy(results['reference']['point']),
                setup_id=results['setup']['id'], repetitions=controls['optimization_runs'],
                directions=controls['directions'], horizon_rule='max(1, ceil(mean triggering count))',
                objective_convention=results['reference']['objective_convention'], uncertainty='95% t interval across runs')
    for order, start in ((9, 1), (10, 5)):
        name = f'figure_{experiment_number}_{order}'
        figures[name] = dict(name=name, schema_version=1,
            test=bool(results['setup'].get('test', False)),
            panels=[deepcopy(figures[f'figure_{experiment_number}_{i}']) for i in range(start, start + 4)],
            setup_id=results['setup']['id'], figsize=(20.8, 5.3))
    return figures

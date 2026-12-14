"""Experiment 7: simulation-driven bandits and fixed-duration RTS comparisons."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.stats import qmc
from tqdm.auto import tqdm

from architectures import class_architectures
from experiment_pipeline import Simulate, Predict
from experiment_analysis import model_based as common
from experiment_analysis.coexistence_prediction import prepare_prediction
from experiment_analysis.multiclass import prepare_training
from experiment_analysis.learning_performance import LEARNING_PERFORMANCE_DEFINITION
from model_calibration.results_registry import read_results, class_key
from model_calibration.threshold_space import ThresholdSpace
from threshold_sequences import RAPSOVA_PER_STA_AP, SR_MAX_THRESHOLD
from model_calibration.morbo_runner import _cpu_rng
from project_paths import PROJECT_ROOT
from scenario_duration import duration_parameters, resolve_simulation_duration
from spatial_reuse_dqn.participation import validate_ap_prop, sr_overhead_scale
from spatial_reuse_dqn.scheduling import validate_sr_parameters
from .bandits import FixedSequences
from .paper_bandits import PaperBandits
from .paper_environment import TestEnvironment
from .experiment import chronological_snapshots
from .evaluation import recommended_sequences
from .settings import atomic_pickle, reward_bounds


ALPHA_PAIRS = common.ALPHA_PAIRS
ALGORITHMS = ('Scalarized UCB', 'Scalarized KG', 'Pareto UCB')
VARIANTS = ('sequences', 'constant')


def load_setup(path, *, test=False, xi_path=None, simulation_duration=2000.,
               scenario_count=20, simulation_repetitions=20, evaluation_repetitions=20,
               optimization_runs=20, optimization_steps=20, candidate_count=20,
               reference_tuples=200, ap_prop=1., seed=42):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    controls = config.pop('experiment')
    params = duration_parameters(config)
    params['channel_freqs'] = {int(k): v for k, v in params['channel_freqs'].items()}
    params['controller_capacity'] = tuple(params['controller_capacity'])
    params['area_sides'] = tuple(params['area_sides'])
    params['simulation_time_horizon'] = resolve_simulation_duration(simulation_duration, float('inf'))
    params['sr_ap_prop'] = validate_ap_prop(ap_prop)
    if type(test) is not bool:
        raise ValueError('TEST must be True or False')
    if params['radio_backend'] != 'python' or params['training_device'] != 'cpu':
        raise ValueError('Experiment 7 uses the Python radio model and CPU training')
    validate_sr_parameters(params)
    duration, dt = params['simulation_time_horizon'], params['sr_time_step']
    if not np.isclose(duration / dt, round(duration / dt)) or duration < dt * params['sr_upload_frequency']:
        raise ValueError('The duration must contain whole SR slots and at least one SR round')
    for name, value in dict(scenario_count=scenario_count, simulation_repetitions=simulation_repetitions,
            evaluation_repetitions=evaluation_repetitions, optimization_runs=optimization_runs,
            optimization_steps=optimization_steps, candidate_count=candidate_count,
            reference_tuples=reference_tuples).items():
        controls[name] = common._integer(value, name)
    controls['seed'] = common._integer(seed, 'SEED', 0)
    if controls['seed'] >= 2**32:
        raise ValueError('SEED must be below 2**32')
    controls['cpu_threads'] = common._integer(controls['cpu_threads'], 'cpu_threads')
    controls['directions'] = 20
    controls['bandit']['directions'] = 20
    scaling = dict(rapsova_per_sta_ap=RAPSOVA_PER_STA_AP, sr=SR_MAX_THRESHOLD)
    if controls['bandit'].setdefault('threshold_scaling', scaling) != scaling:
        raise ValueError('Bandit arms must use the same threshold bounds as the other experiments.')
    classes = (*class_architectures(params), *params['channel_freqs'])
    models = None
    if test:
        path = Path(xi_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'TEST requires {path}')
        matrices = read_results(path)
        missing = [class_key(key) for key in classes if class_key(key) not in matrices]
        if missing:
            raise ValueError('Missing TEST Xi matrices: ' + ', '.join(missing))
        for key in classes:
            value = np.asarray(matrices[class_key(key)], float)
            if value.shape != (4, 4) or not np.isfinite(value).all():
                raise ValueError(f'Invalid TEST Xi matrix for {key}')
        models = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    paths = [PROJECT_ROOT / 'src' / name for name in
        ('threshold_sequences.py', 'simulation.py', 'experiment_analysis/multiclass.py', 'experiment_analysis/coexistence_sr.py',
         'experiment_analysis/learning_performance.py', 'experiment_analysis/coexistence_prediction.py',
         'experiment_analysis/model_based.py', 'experiment_analysis/horizon_selection.py',
         'experiment_analysis/paper_metrics.py', 'experiment_analysis/coexistence_scenario.py',
         'experiment_analysis/multiclass_scenario.py', 'scenario_generation.py',
         'spatial_reuse_dqn/network_controller.py')]
    for directory in ('model_free', 'model_calibration', 'experiment_pipeline'):
        paths.extend((PROJECT_ROOT / 'src' / directory).glob('*.py'))
    paths.extend((PROJECT_ROOT / 'third_party' / 'cosmic_octopi_bandits').glob('*.py'))
    source_digest = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(set(paths)))).hexdigest()
    setup = dict(parameters=params, controls=controls, classes=classes, alpha_pairs=ALPHA_PAIRS,
        test=test, models=models, source_digest=source_digest,
        learning_performance_definition=LEARNING_PERFORMANCE_DEFINITION)
    setup['id'] = common._digest(setup)
    return setup


def results_directory(setup, experiment_dir):
    return Path(experiment_dir) / 'Results' / 'model_free' / ('TEST' if setup['test'] else 'normal') / setup['id']


class Rollouts:
    """Shared full-duration inputs and common random streams across candidates."""
    def __init__(self, setup, ensemble, folder, *, run_index=0, stage=5):
        self.setup, self.ensemble, self.folder = setup, ensemble, Path(folder)
        self.run_index, self.stage = run_index, stage
        self.inputs = {}
        self.space = ThresholdSpace(ensemble['horizons'])

    def _input(self, record):
        index = record['index']
        if index not in self.inputs:
            if self.setup['test']:
                self.inputs[index] = TestEnvironment(prepare_prediction(
                    record['scenario'], None, self.setup['models']['path'],
                    sr_options=self.setup['controls']['sr_options'],
                    simulation_duration=self.setup['parameters']['simulation_time_horizon'],
                    bound_test_forecasts=True))
            else:
                self.inputs[index] = prepare_training(record['scenario'], self.ensemble['parameters'],
                    record['seed'], simulation_duration=self.setup['parameters']['simulation_time_horizon'])
        return self.inputs[index]

    def phase(self, record, policy, seed, *, always_upload=False):
        prepared = self._input(record)
        with _cpu_rng(seed, self.setup['controls']['cpu_threads']):
            if self.setup['test']:
                return Predict(prepared, policy, protocol='online_policy', seed=seed,
                    always_upload=always_upload,
                    simulation_duration=self.setup['parameters']['simulation_time_horizon'])
            return Simulate(prepared, policy, protocol='online_policy', seed=seed,
                sr_options=self.setup['controls']['sr_options'], progress=False,
                always_upload=always_upload,
                simulation_duration=self.setup['parameters']['simulation_time_horizon'])

    def evaluate(self, sequences, *, always_upload=False, progress=False):
        vector = self.space.flatten(sequences)
        identity = common._digest((self.setup['id'], self.ensemble['id'], self.stage,
                                  self.run_index, vector, always_upload))
        path = self.folder / f'{identity}.pkl'
        saved = common._load_cached(path, identity)
        if saved is not None:
            return saved
        realizations, audits, streams = [], [], []
        tasks = [(record, repetition) for record in self.ensemble['records']
                 for repetition in range(self.setup['controls']['evaluation_repetitions'])]
        for record, repetition in tqdm(tasks, desc='Candidate realizations', unit='phase',
                                       leave=False, disable=not progress):
            seed = common._seed(self.setup, self.stage, self.run_index, record['index'], repetition)
            part_id = common._digest((identity, record['index'], repetition))
            part_path = self.folder / 'realizations' / f'{part_id}.pkl'
            row = common._load_cached(part_path, part_id)
            if row is None:
                policy = FixedSequences(sequences, self.setup['controls']['bandit']['threshold_scaling'])
                row = self.phase(record, policy, seed, always_upload=always_upload)
                common._save_cached(part_path, part_id, row)
            realizations.append(row['objectives'])
            audits.append(row['prediction_reward_limits'])
            streams.append((record['seed'], seed))
        values = np.asarray(realizations, float)
        return common._save_cached(path, identity, dict(mean=values.mean(axis=0), realizations=values,
            streams=streams, prediction_reward_limits=audits, always_upload=always_upload))


def prepare_reference(setup, experiment_dir, *, reference_file=None, progress=True):
    """Freeze eta before any comparisons; optional explicit Experiment 6 reference."""
    base = results_directory(setup, experiment_dir)
    file_digest = None if reference_file is None else hashlib.sha256(Path(reference_file).read_bytes()).hexdigest()
    identity = common._digest((setup['id'], 'reference_v1', file_digest))
    path = base / 'reference.pkl'
    saved = common._load_cached(path, identity)
    if saved is not None:
        return saved
    reference = None
    if reference_file is not None:
        with Path(reference_file).open('rb') as stream:
            previous = pickle.load(stream)
        reference = deepcopy(previous.get('result', previous))
        point = np.asarray(reference['point'], float)
        if point.shape != (2,) or not np.isfinite(point).all() or np.any(point < 0):
            raise ValueError('Reference must contain two finite nonnegative coordinates')
        reference['source'] = str(Path(reference_file).resolve())
    elif not setup['test']:
        reference = common._previous_reference(setup, PROJECT_ROOT / 'Experiment 5' / 'Results' / 'paper_calibration_error')
    if reference is None:
        print('Preparing a separate Sobol reference batch using', 'Predict.' if setup['test'] else 'Simulate.')
        pair = (setup['parameters']['alpha_1'], setup['parameters']['alpha_7'])
        ensemble = common.prepare_ensemble(setup, pair, Path(experiment_dir) / 'Scenario', stage=0, progress=progress)
        oracle = Rollouts(setup, ensemble, base / 'reference_realizations', stage=3)
        count = setup['controls']['reference_tuples']
        design = qmc.Sobol(oracle.space.dimension, scramble=True, seed=common._seed(setup, 4)).random_base2(
            (count - 1).bit_length())[:count]
        observations = []
        for vector in tqdm(design, desc='Reference tuples', disable=not progress):
            rows = oracle.evaluate(oracle.space.unflatten(vector), progress=progress)['realizations'].copy()
            rows[:, 1] *= -1
            observations.append(rows)
        observations = np.concatenate(observations)
        reference = dict(point=1.1 * observations.max(axis=0), measurements=observations,
            source='Dedicated all-class Sobol batch', normalized_sobol=design,
            horizon_rule='max(1, ceil(mean triggering count))')
    reference.update(setup_id=setup['id'], test=setup['test'],
        objective_convention='(overhead, negative pooled mean learning performance)',
        rule='1.1 times each maximum observed positive metric')
    return common._save_cached(path, identity, reference)


def _learn(setup, ensemble, oracle, algorithm, run, folder, *, progress):
    controls = setup['controls']
    identity = common._digest((setup['id'], ensemble['id'], algorithm, run))
    cache = Path(folder) / f'{algorithm}_training_{run:03d}.pkl'
    saved = common._load_cached(cache, identity)
    if saved is not None:
        return saved
    bounds, _ = reward_bounds({'training': {r['seed']: r['scenario'] for r in ensemble['records']}},
                             ensemble['parameters'], controls)
    for key in bounds:
        if not isinstance(key, tuple):
            bounds[key][0] *= max(1., sr_overhead_scale(setup['parameters']['sr_ap_prop']))
    tasks = [(record, repetition) for record in ensemble['records']
             for repetition in range(controls['simulation_repetitions'])]
    progress_path = Path(folder) / f'{algorithm}_training_{run:03d}_progress.pkl'
    partial = common._load_cached(progress_path, identity)
    if partial is None:
        policy = PaperBandits(algorithm, ensemble['horizons'], bounds, controls['bandit'],
                             seed=common._seed(setup, 7, run), phases=len(tasks))
        phases = []
    else:
        policy, phases = partial['policy'], partial['phases']
    for record, repetition in tqdm(tasks[len(phases):], initial=len(phases), total=len(tasks),
            desc=f'{algorithm}: run {run + 1}', unit='phase', disable=not progress):
        seed = common._seed(setup, 2, run, record['index'], repetition)
        measured = oracle.phase(record, policy, seed)
        phases.append(dict(scenario_seed=record['seed'], seed=seed, repetition=repetition,
            event_counts=dict(policy.total_counts),
            feedback_counts={key: agent.n for key, agent in policy.agents.items()}, **measured))
        # Only the latest resumable policy state; never serialize a WLAN scenario.
        common._save_cached(progress_path, identity, dict(policy=policy, phases=phases))
    snapshots = chronological_snapshots(policy.finish(), controls['optimization_steps'])
    recommendations = [row['recommended_arms'] for row in snapshots]
    result = dict(algorithm=algorithm, run=run, phases=phases, snapshots=snapshots, recommendations=recommendations,
                  initialization_pulls_per_class=(len(controls['bandit']['arms']) * controls['directions']
                    * controls['bandit']['kg_initial_pulls'] if algorithm == 'Scalarized KG' else
                    len(controls['bandit']['arms']) * controls['directions'] if algorithm == 'Scalarized UCB'
                    else len(controls['bandit']['arms'])))
    return common._save_cached(cache, identity, result)


def run_experiment(setup, reference, experiment_dir, *, progress=True):
    if reference['setup_id'] != setup['id']:
        raise ValueError('Prepare the reference for this setup first')
    controls = setup['controls']
    base = results_directory(setup, experiment_dir)
    cases = []
    for case_index, pair in enumerate(ALPHA_PAIRS):
        case_dir = base / f'case_{case_index + 1}'
        identity = common._digest((setup['id'], pair, reference['point']))
        saved = common._load_cached(case_dir / 'case.pkl', identity)
        if saved is not None:
            cases.append(saved)
            continue
        # Same SeedSequence(stage=1, index) and physical settings as Experiment 6.
        ensemble = common.prepare_ensemble(setup, pair, Path(experiment_dir) / 'Scenario', progress=progress)
        case = dict(pair=pair, coverage=ensemble['coverage'], horizons=ensemble['horizons'],
            scenario_seeds=[r['seed'] for r in ensemble['records']], runs=[], always_upload=[], training=[])
        shared_inputs = {}
        for run in range(controls['optimization_runs']):
            oracle = Rollouts(setup, ensemble, case_dir / 'evaluations', run_index=run)
            oracle.inputs = shared_inputs
            zero = {key: np.zeros(h) for key, h in ensemble['horizons'].items()}
            always = oracle.evaluate(zero, always_upload=True, progress=progress)
            case['always_upload'].append(dict(run=run, mean=always['mean'],
                hypervolume=common.rts_hypervolume([always['mean']], reference['point'])))
            for algorithm in ALGORITHMS:
                learned = _learn(setup, ensemble, oracle, algorithm, run, case_dir, progress=progress)
                case['training'].append(dict(algorithm=algorithm, run=run,
                    initialization_pulls_per_class=learned['initialization_pulls_per_class'],
                    phases=[{key: p[key] for key in ('scenario_seed', 'repetition', 'event_counts', 'feedback_counts')}
                            for p in learned['phases']]))
                for variant in VARIANTS:
                    history = []
                    space = ThresholdSpace(ensemble['horizons'] if variant == 'sequences'
                                           else dict.fromkeys(ensemble['horizons'], 1))
                    for step, recommendations in enumerate(tqdm(learned['recommendations'],
                            desc=f'{algorithm}: {variant}', unit='checkpoint', disable=not progress)):
                        # Fixed Sobol draws map into the recommended arm sets, avoiding
                        # an intractable Cartesian product. No exhaustive-set claim.
                        vectors, unseen = recommended_sequences(space, recommendations, controls['bandit']['arms'],
                            count=controls['candidate_count'], seed=common._seed(setup, 6, case_index, run),
                            include_constants=False)
                        means = []
                        for vector in vectors:
                            sequences = space.unflatten(vector)
                            if variant == 'constant':
                                sequences = {key: np.full(ensemble['horizons'][key], value[0])
                                             for key, value in sequences.items()}
                            means.append(oracle.evaluate(sequences, progress=progress)['mean'])
                        means = np.asarray(means)
                        history.append(dict(step=step, n_candidates=len(means), unobserved_classes=unseen,
                            candidate_vectors=vectors, mean_objectives=means,
                            rts_hypervolume=common.rts_hypervolume(means, reference['point'])))
                    case['runs'].append(dict(run=run, method=algorithm, variant=variant, history=history))
        cases.append(common._save_cached(case_dir / 'case.pkl', identity, case))
        del oracle, ensemble, shared_inputs
    results = dict(setup=setup, reference=reference, cases=cases)
    atomic_pickle(base / 'results.pkl', results)
    return results


def figure_data(results):
    return common.figure_data(results, algorithms=ALGORITHMS, experiment_number=7)

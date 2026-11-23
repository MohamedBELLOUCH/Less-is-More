"""Experiment configuration, scenario persistence and complete-result caches."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import io
import os
from pathlib import Path
from project_paths import PROJECT_ROOT, source_files, source_name
import pickle
import platform
import tempfile
import time

import joblib
import numpy as np
from tqdm import trange

from architectures import class_architectures, make_q_network
from experiment_analysis.horizon_selection import count_triggering_events, median_horizons
from experiment_analysis.paper_metrics import model_payload_bytes
from experiment_pipeline import Generate
from model_calibration.objective import integer_horizons
from model_calibration.morbo_runner import _cpu_rng
from spatial_reuse_dqn.agent import InstantDQNAgent
from spatial_reuse_dqn.config import DQNConfig

ROOT = PROJECT_ROOT


def load_settings(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    params = deepcopy(config)
    options = params.pop('experiment')
    if params.get('radio_backend') != 'python' or not params.get('sr_enabled'):
        raise ValueError('Experiment 7 requires the Python backend with SR enabled')
    if params.get('training_device') != 'cpu' or options['sr_options'].get('device') != 'cpu':
        raise ValueError('Use CPU for this experiment, matching the preceding experiments')
    train, held_out = options['training_scenario_seeds'], options['evaluation_scenario_seeds']
    if not train or not held_out or len(train) % 2 != 1:
        raise ValueError('Provide an odd positive number of training scenario seeds and held-out seeds')
    if set(train) & set(held_out):
        raise ValueError('Training and held-out scenario seeds must be disjoint')
    if options.get('training_backend') != 'xi' or options['evaluation']['backend'] != 'xi':
        raise ValueError('Experiment 7 uses Xi rewards for both learning and evaluation')
    if any(len(set(seeds)) != len(seeds) for seeds in
           (train, held_out, options['evaluation_reward_seeds'])):
        raise ValueError('Seeds within each collection must be distinct')
    if len(options['evaluation_reward_seeds']) < 2:
        raise ValueError('Use at least two rollout realizations per sequence for RTS')
    for value in train + held_out + options['evaluation_reward_seeds']:
        if type(value) is not int or not 0 <= value < 2**32:
            raise ValueError('Seeds must be integers in [0, 2**32)')
    for value in (options['checkpoint_count'], options['cpu_threads'],
                  options['training_event_budget_per_class'], options['bandit']['directions'],
                  options['evaluation']['n_sequences'], options['evaluation']['hypervolume_directions']):
        if type(value) is not int or value < 1:
            raise ValueError('Budgets and counts must be positive integers')
    return params, options


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def source_fingerprint():
    digest = hashlib.sha256()
    paths = source_files(ROOT, ('model_free', 'model_calibration', 'experiment_analysis',
        'spatial_reuse_dqn', 'third_party/cosmic_octopi_bandits', 'third_party/morbo'), recursive=True)
    for path in sorted(paths):
        digest.update(source_name(path, ROOT).encode())
        digest.update(path.read_bytes())
    dependencies = {'python': platform.python_version()}
    for package in ('numpy', 'scipy', 'torch', 'botorch', 'gpytorch'):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    digest.update(json.dumps(dependencies, sort_keys=True).encode())
    return digest.hexdigest()


def atomic_pickle(path, value):
    """Publish a complete cache, retrying temporary Windows file locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix='.tmp')
    complete = False
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        complete = True
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                return
            except PermissionError as error:
                if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 9:
                    error.add_note(
                        f'The previous cache was not replaced. Complete new data is retained at {temporary}. '
                        'Close any process holding the checkpoint and rerun the failed cell to resume.')
                    raise
                time.sleep(min(0.05 * 2**attempt, 0.5))
    finally:
        # Keep a fully written file if replacement fails; never delete the old cache.
        if not complete:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def cached_call(folder, identity, function):
    signature = hashlib.sha256(json.dumps(_jsonable(identity), sort_keys=True,
                                          allow_nan=False).encode()).hexdigest()
    path = Path(folder)/f'{signature}.pkl'
    if path.is_file():
        with path.open('rb') as stream:
            saved = pickle.load(stream)
        if saved['signature'] != signature:
            raise ValueError('Cache identity mismatch')
        return saved['result'], True
    result = function()
    atomic_pickle(path, {'signature': signature, 'identity': _jsonable(identity), 'result': result})
    return result, False


def prepare_scenarios(path, *, progress=True):
    """Generate only when explicitly called; always save/reuse complete scenarios."""
    path = Path(path).resolve()
    params, options = load_settings(path)
    groups, files, generation_logs = {}, {}, {}
    for name, seeds in (('training', options['training_scenario_seeds']),
                        ('evaluation', options['evaluation_scenario_seeds'])):
        groups[name], files[name], generation_logs[name] = {}, {}, {}
        for index in trange(len(seeds), desc=f'{name.title()} scenarios', disable=not progress):
            seed = seeds[index]
            # Keep the generator's tqdm bars; retain its verbose stdout in the
            # saved setup instead of printing repeated cache/status messages.
            output = io.StringIO()
            with redirect_stdout(output):
                scenario, saved = Generate(params, seed, (5, 3),
                    path.parent/'Scenario', protocol='cached_scenario')
            generation_logs[name][seed] = output.getvalue()
            groups[name][seed], files[name][seed] = scenario, saved
    counts = {seed: count_triggering_events(s) for seed, s in groups['training'].items()}
    medians = median_horizons(counts)
    integer_horizons(medians)
    medians = {key: int(value) for key, value in medians.items()}
    per_class_bounds, payloads = reward_bounds(groups, params, options)
    totals = {key: sum(row[key] for row in counts.values()) for key in medians}
    budget = options['training_event_budget_per_class']
    training_horizons = {key: min(budget, totals[key]) for key in medians}
    # Even rarely visited classes keep their own agent. The coverage table makes
    # an initialization-only or entirely unseen class explicit.
    summary = {'parameters': params, 'options': options, 'horizon_medians': medians,
               'training_counts': counts, 'training_horizons': training_horizons, 'files': files,
               'generation_logs': generation_logs}
    (path.parent/'scenario_setup.json').write_text(
        json.dumps(_jsonable(summary), indent=2, allow_nan=False)+'\n', encoding='utf-8')
    identities = {role: {seed: {'scenario_digest': joblib.hash(scenario, hash_name='sha1')}
                         for seed, scenario in members.items()} for role, members in groups.items()}
    return {**summary, 'scenarios': groups, 'bounds': per_class_bounds, 'payloads': payloads,
            'directory': path.parent, 'parameters_path': path,
            'identity': {'config': {'parameters': params, 'options': options},
                         'scenarios': identities, 'source_fingerprint': source_fingerprint()}}


def reward_bounds(groups, params, options):
    """Fixed upload-byte bounds and unit scaling for mean learning performance."""
    classes = class_architectures(params)
    keys = [*classes, *params['channel_freqs']]
    maxima = dict.fromkeys(keys, 1)
    episode_maxima = dict.fromkeys(keys, 1)
    for scenarios in groups.values():
        for scenario in scenarios.values():
            interactions = Counter()
            for time, identifiers in scenario['decision_times_dict'].items():
                interactions.update(i for i in set(identifiers) if i in scenario['subcontrollers_agents'])
                counts = Counter(tuple(scenario['subcontrollers_agents'][i].MDP_class)
                    for i in set(identifiers) if i in scenario['subcontrollers_agents']
                    and scenario['subcontrollers_agents'][i].upload_instant == time)
                for key, count in counts.items():
                    maxima[key] = max(maxima[key], count)
            for identifier, count in interactions.items():
                agent = scenario['subcontrollers_agents'][identifier]
                key = tuple(agent.MDP_class)
                episode_maxima[key] = max(episode_maxima[key], count // agent.episode_length)
            counts = Counter(meta['mdp_class'] for meta in scenario['sr_agents'].values())
            for key, count in counts.items():
                maxima[key] = max(maxima[key], count)
                episode_maxima[key] = max(episode_maxima[key], int(np.ceil(
                    scenario['simulation_params']['sr_upload_frequency'] / options['sr_options']['episode_length'])))
    with _cpu_rng(0, options['cpu_threads']):
        payloads = {key: model_payload_bytes(make_q_network(*key, architecture).get_parameters())+8
                    for key, architecture in classes.items()}
        sr = options['sr_options']
        config = replace(DQNConfig(**sr['agent_config']), observation_dim=sr['history_length'],
                         action_count=len(sr['cca_thresholds_dbm']), action_values=tuple(sr['cca_thresholds_dbm']))
        payload = model_payload_bytes(InstantDQNAgent(config, device='cpu').online_network.state_dict())+8
        payloads.update(dict.fromkeys(params['channel_freqs'], payload))
    return {k: np.array([maxima[k]*payloads[k], 1.], float) for k in keys}, payloads

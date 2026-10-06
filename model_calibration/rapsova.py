"""Reproducible, resumable implementation of the RAPSOVA calibration algorithm."""

from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from numbers import Integral
from pathlib import Path
import pickle
import platform

import numpy as np
import torch
from tqdm import trange

from architectures import architecture_classes, class_architectures, make_q_network
from cluster_environment import Cluster_Environment
from experiment_analysis.transfer_learning import _seeded
from mobility import HoldingTimeField
from nodes import AP, STA
from python_radio import configure_python_radio, radio_config_from_params
from response_timing import class_response_time
from rl_common import resolve_device
from .fitting import fit_ou, regress_calibration
from .geometry import generate_cluster_pairs

SCHEMA = 'rapsova_log_ou_no_intercept_v1'
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_parameters(path):
    """Read the JSON afresh; no notebook/global simulation-parameter overlay."""
    with Path(path).open(encoding='utf-8-sig') as handle:
        params = json.load(handle)
    validate_parameters(params)
    return params


def validate_parameters(params):
    c = params['calibration']
    for key in ('beta_1', 'beta_2', 'beta_3', 'beta_4', 'episode_length', 'cpu_threads'):
        value = c[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'calibration.{key} must be a positive integer')
    if not 4 <= c['beta_3'] <= c['beta_4']:
        raise ValueError('Require 4 <= beta_3 <= beta_4 for positive three-parameter OU fitting')
    if c['beta_1'] * c['beta_2'] <= 4 or c['beta_2'] < 2:
        raise ValueError('Use beta_2 >= 2 and beta_1*beta_2 > 4 for the 4-column regression')
    s = np.asarray(c['parameter_pairs'], float)
    if (s.ndim != 2 or s.shape[1] != 2 or not len(s) or not np.isfinite(s).all()
            or np.any(s <= 0)):
        raise ValueError('calibration.parameter_pairs must be a finite nonempty set of positive (alpha_1, alpha_7)')
    if len(np.unique(s, axis=0)) != len(s):
        raise ValueError('parameter_pairs is a set: remove duplicate pairs')
    if len(s) > 1 and np.linalg.matrix_rank(s) < 2:
        raise ValueError('parameter_pairs must vary alpha_1 and alpha_7 without a fixed ratio to identify Xi')
    mapping = class_architectures(params)
    classes = list(mapping) if c['classes'] == 'all' else c['classes']
    if not classes:
        raise ValueError('Select at least one RAPSOVA class')
    for pair in classes:
        if (len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in pair)
                or tuple(pair) not in mapping):
            raise ValueError(f'Invalid learned class {pair}; use 2 <= n <= N and 2 <= m <= M')
    if len({tuple(pair) for pair in classes}) != len(classes):
        raise ValueError('Remove duplicate calibration classes')
    seed = params['seed']
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if params.get('radio_backend') not in ('python', 'ns3'):
        raise ValueError('radio_backend must be python or ns3')
    if params.get('reward_mode') not in ('legacy', 'shannon_demand_load_v1'):
        raise ValueError('reward_mode must be legacy or shannon_demand_load_v1')
    if params['radio_backend'] == 'ns3' and params['ns3']['reward_mode'] != params['reward_mode']:
        raise ValueError('The ns3 and top-level reward_mode must match')
    for key in ('N_APs', 'alpha_6', 'ap_placement_sigma', 'sta_region_side_mean', 'time_step'):
        if isinstance(params[key], bool) or not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if (len(params['area_sides']) != 2 or not np.isfinite(params['area_sides']).all()
            or min(params['area_sides']) <= 0):
        raise ValueError('area_sides must contain two positive finite lengths')
    for key in ('beta', 'sta_region_side_variance'):
        if not np.isfinite(params[key]) or params[key] < 0:
            raise ValueError(f'{key} must be nonnegative and finite')
    if not params['channel_freqs'] or not params['sta_base_params']['data_rates']:
        raise ValueError('Specify at least one channel and one required data rate')
    for key, value in c.get('geometry', {}).items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'calibration.geometry.{key} must be a positive integer')
    ou = c.get('ou', {})
    rates = np.asarray(ou.get('initial_rates', [.01, .1, 1.]), float)
    if rates.ndim != 1 or not len(rates) or not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError('calibration.ou.initial_rates must contain positive finite starting rates')
    floor = ou.get('positive_floor', 1e-7)
    if isinstance(floor, bool) or not np.isfinite(floor) or floor <= 0:
        raise ValueError('calibration.ou.positive_floor must be positive and finite')
    maxiter = ou.get('maxiter', 2000)
    if isinstance(maxiter, bool) or not isinstance(maxiter, Integral) or maxiter < 1:
        raise ValueError('calibration.ou.maxiter must be a positive integer')
    radio_config_from_params(params)
    resolve_device(params['training_device'])
    return [tuple(pair) for pair in classes]


def _seed(params, pair, breadth, depth, stream):
    return int(np.random.SeedSequence([params['seed'], *pair, breadth, depth, stream])
               .generate_state(1)[0])


def _signature(params, pair):
    """Changes to the JSON, implementation or dependency versions invalidate cache."""
    digest = hashlib.sha256(json.dumps([SCHEMA, params, pair], sort_keys=True,
                                       allow_nan=False).encode())
    files = list(PROJECT_ROOT.glob('*.py'))
    for directory in ('model_calibration', 'experiment_analysis', 'ns3_backend'):
        files.extend(p for p in (PROJECT_ROOT / directory).rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.cpp', '.h'))
    for path in sorted(files):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    dependencies = {package: version(package) for package in
                    ('numpy', 'scipy', 'torch', 'pymle-diffusion', 'shapely', 'scikit-learn', 'ortools')}
    dependencies['python'] = platform.python_version()
    digest.update(json.dumps(dependencies, sort_keys=True).encode())
    return digest.hexdigest(), dependencies


def _save_checkpoint(path, checkpoint):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(checkpoint, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def _make_branch(params, pair, p, architecture):
    rng = np.random.default_rng(_seed(params, pair, p, 0, 0))
    values = params['calibration']['parameter_pairs']
    alpha_1, alpha_7 = values[int(rng.integers(len(values)))]
    try:
        geometry = generate_cluster_pairs(params, *pair, alpha_1, rng=rng)
    except ValueError as exc:
        raise ValueError(f'RAPSOVA class {pair}, breadth run {p + 1}: {exc}') from exc
    width, height = params['area_sides']
    field = HoldingTimeField.sample((0, width, 0, height), alpha_7,
                                     params['mobility_field_points'], rng=rng)
    with _seeded(_seed(params, pair, p, 0, 1)):
        theta = deepcopy(make_q_network(*pair, architecture).get_parameters())
    return {'alpha_1': alpha_1, 'alpha_7': alpha_7, 'geometry': geometry,
            'field': field, 'initial_parameters': theta, 'visits': []}


def make_cluster(params, pair, cluster_pair, field, episodes):
    """Reuse STA/GridMobility and the shared reward on the class response clock."""
    steps = episodes * params['calibration']['episode_length']
    response = class_response_time(params, *pair)
    times = np.arange(steps + 1, dtype=float) * response
    frequencies = list(params['channel_freqs'].values())
    aps = [AP(i, position.copy(), [[0., np.inf]], np.random.choice(frequencies),
              **params['ap_base_params']) for i, position in enumerate(cluster_pair['ap_positions'])]
    configure_python_radio(aps, params)
    for ap in aps:
        ap.cluster_membership_history[0] = 0
    stas = [STA(i, 0., np.inf, region, params['sta_base_params']['data_rates'], params['time_step'],
                max_tx_power=params['sta_base_params'].get('max_tx_power', 20), trajectory_horizon=0,
                alpha_6=params['alpha_6'], mobility_field=field)
            for i, region in enumerate(cluster_pair['sta_regions'])]
    t = 0.
    while t < times[-1]:
        t = min(min(sta.next_mobility_time for sta in stas), times[-1])
        for sta in stas:
            sta.ensure_position_at(t)
    env = Cluster_Environment(stas, aps, beta=params['beta'])
    env.reward_mode = params['reward_mode']
    env.time_step, env.response_time, env.scenario_duration = params['time_step'], response, float(times[-1])
    return env, times


def _train_visit(params, pair, branch, p, q, theta, epsilon, architecture, progress):
    c = params['calibration']
    rng = np.random.default_rng(_seed(params, pair, p, q, 2))
    k = int(rng.integers(len(branch['geometry']['pairs'])))
    episodes = int(rng.integers(c['beta_3'], c['beta_4'] + 1))
    layout_seed = _seed(params, pair, p, q, 3)
    training_seed = _seed(params, pair, p, q, 4)
    with _seeded(layout_seed):
        env, times = make_cluster(params, pair, branch['geometry']['pairs'][k], branch['field'], episodes)
    _, agent_class, _ = architecture_classes(architecture)
    with _seeded(training_seed):
        if params['radio_backend'] == 'ns3':
            from ns3_backend.environment import train_fixed_agent
            trained = train_fixed_agent(
                agent_class, env, params, theta, epsilon, episodes, c['episode_length'], times,
                seed=training_seed, options={'device': params['training_device']}, progress=progress)
        else:
            # Same constructors/defaults as RAPSOVA: fresh replay/Adam/target on
            # each new cluster, carried weights AND epsilon. Includes AQL proposal.
            agent = agent_class(env, deepcopy(theta), epsilon_start=epsilon, device=params['training_device'])
            initial = deepcopy(agent.get_parameters())
            rewards = agent.train(episodes, max_steps=c['episode_length'], decision_times=times,
                                  verbose=False, progress=progress)
            trained = {'episode_rewards': np.asarray(rewards, float), 'initial_parameters': initial,
                       'final_parameters': deepcopy(agent.get_parameters()),
                       'initial_epsilon': epsilon, 'final_epsilon': float(agent.epsilon)}
    trained.update({'breadth': p, 'depth': q, 'cluster_index': k, 'episodes': episodes,
                    'layout_seed': layout_seed, 'training_seed': training_seed,
                    'duration_s': float(times[-1]), 'response_time_s': float(times[1] - times[0])})
    return trained


def _calibrate_class(params, pair, directory, progress):
    c = params['calibration']
    signature, dependencies = _signature(params, pair)
    destination = directory / f'n{pair[0]}_m{pair[1]}' / signature
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / 'checkpoint.pkl'
    architecture = class_architectures(params)[pair]
    if checkpoint_path.exists():
        with checkpoint_path.open('rb') as handle:
            checkpoint = pickle.load(handle)
        if checkpoint['signature'] != signature:
            raise ValueError('Checkpoint signature mismatch')
    else:
        checkpoint = {'schema': SCHEMA, 'signature': signature, 'parameters': deepcopy(params),
                      'target_class': pair, 'architecture': architecture, 'branches': [],
                      'dependencies': dependencies}
    # One plain text bar per class, counting calibration visits. Keep the
    # shared agent's detailed training bars disabled to avoid nested output.
    for index in trange(c['beta_1'] * c['beta_2'], desc=f'{pair} {architecture}',
                        unit='visit', disable=not progress):
        p, q = divmod(index, c['beta_2'])
        if len(checkpoint['branches']) == p:
            checkpoint['branches'].append(_make_branch(params, pair, p, architecture))
            _save_checkpoint(checkpoint_path, checkpoint)
        branch = checkpoint['branches'][p]
        if q == 0:
            theta, epsilon = branch['initial_parameters'], 1.
            x1, x2 = 0., 0.
        if len(branch['visits']) == q:
            record = _train_visit(params, pair, branch, p, q, theta, epsilon, architecture, False)
            record['X'] = [x1, x2, branch['alpha_1'], branch['alpha_7']]
            branch['visits'].append(record)
            # Preserve expensive training even if the following OU fit fails.
            _save_checkpoint(checkpoint_path, checkpoint)
        record = branch['visits'][q]
        if 'ou_fit' not in record:
            try:
                record['ou_fit'] = fit_ou(record['episode_rewards'], c.get('ou'))
            except (ValueError, RuntimeError) as exc:
                raise RuntimeError(f'OU fit failed for class {pair}, breadth {p+1}, depth {q+1}. '
                                   f'Training is saved in {checkpoint_path}. {exc}') from exc
            record['Y'] = [*record['ou_fit']['log_parameters'], float(record['episode_rewards'][0])]
            _save_checkpoint(checkpoint_path, checkpoint)
        theta, epsilon = record['final_parameters'], record['final_epsilon']
        x1 = max(x1, float(np.max(record['episode_rewards'])))
        x2 = float(np.mean(record['episode_rewards']))
    records = [v for b in checkpoint['branches'] for v in b['visits']]
    fitted = regress_calibration([v['X'] for v in records], [v['Y'] for v in records])
    fitted.update({'schema': SCHEMA, 'signature': signature, 'target_class': pair,
                   'architecture': architecture, 'output_directory': str(destination),
                   'checkpoint_path': str(checkpoint_path),
                   'ou_boundary_fits': sum(any(v['ou_fit']['at_positive_floor']) for v in records)})
    for name in ('Xi', 'Sigma'):
        np.savetxt(destination / f'{name}.csv', fitted[name], delimiter=',',
                   header=','.join(fitted['target_names']), comments='')
    np.savez_compressed(destination / 'calibration.npz',
                        **{key: fitted[key] for key in ('Xi', 'Sigma', 'X', 'Y', 'residuals')})
    metadata = {key: value for key, value in fitted.items() if not isinstance(value, np.ndarray)}
    metadata.update({'parameters': params, 'dependencies': dependencies,
                     'regression': 'Y = X @ Xi (no intercept)',
                     'Sigma_estimator': 'residual.T @ residual / (N - rank(X))',
                     'prediction': '[zeta1,zeta2,zeta3] = exp((x @ Xi)[:3]); r1 = (x @ Xi)[3]'})
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    return fitted


def run_calibration(parameters_path, *, output_directory=None, progress=True):
    """Run all selected classes; identical completed visits load from local cache.

    The JSON is reread on EVERY call. Paths are relative to that JSON's folder,
    not the notebook's current working directory. No training occurs on import.
    """
    path = Path(parameters_path).resolve()
    params = load_parameters(path)
    classes = validate_parameters(params)
    if params['radio_backend'] == 'ns3':
        from ns3_backend.client import check_runtime
        check_runtime(params)
    directory = Path(output_directory) if output_directory is not None else path.parent / 'Results'
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(params['calibration']['cpu_threads'])
        return {pair: _calibrate_class(params, pair, directory, progress) for pair in classes}
    finally:
        torch.set_num_threads(previous_threads)

"""Channel-wise SR calibration using the existing shared-slot InstL controller."""

from copy import deepcopy
import hashlib
import json
from numbers import Integral
from pathlib import Path
import pickle

import numpy as np
import torch
from tqdm import trange

from cluster_environment import Cluster_Environment
from experiment_analysis.transfer_learning import _seeded
from mobility import HoldingTimeField
from nodes import AP, STA
from python_radio import configure_python_radio
from spatial_reuse_dqn.config import DQNConfig
from spatial_reuse_dqn.federation import average_local_models, _broadcast
from spatial_reuse_dqn.network_controller import ChannelSRController
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from spatial_reuse_dqn.toy_experiment import _action_space
from .fitting import ConstantRewardsError, fit_ou, regress_calibration
from .geometry import generate_cluster_pairs
from .rapsova import PROJECT_ROOT, _save_checkpoint, _signature, validate_parameters as validate_wlan

SCHEMA = 'sr_episode_log_ou_no_intercept_v1'


def load_parameters(path):
    """Read SR's own WLAN/calibration JSON on every call."""
    with Path(path).open(encoding='utf-8-sig') as handle:
        params = json.load(handle)
    validate_parameters(params)
    return params


def validate_parameters(params):
    c = params['calibration']
    for name in ('beta_1', 'beta_2', 'Q', 'episode_length', 'cpu_threads', 'history_length'):
        value = c[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'calibration.{name} must be a positive integer')
    if c['Q'] % c['episode_length'] or c['Q'] // c['episode_length'] < 4:
        raise ValueError('Q must be a multiple of episode_length with at least four completed '
                         'episodes per round for each AP\'s OU fit')
    if params.get('radio_backend') != 'python':
        raise ValueError('SR calibration uses radio_backend="python"')
    if params.get('training_device') != 'cpu':
        raise ValueError('SR calibration uses training_device="cpu"')
    dt = params['sr_time_step']
    if isinstance(dt, bool) or not np.isfinite(dt) or dt <= 0:
        raise ValueError('sr_time_step must be positive and finite')
    channels = list(params['channel_freqs']) if c['channels'] == 'all' else c['channels']
    if (not isinstance(channels, list) or not channels or len(set(channels)) != len(channels)
            or any(ch not in params['channel_freqs'] for ch in channels)):
        raise ValueError('calibration.channels must be "all" or a distinct list of configured channel keys')
    if not 0 <= c['downlink_fraction'] <= 1:
        raise ValueError('downlink_fraction must lie in [0, 1]')
    if not np.isfinite(c['initial_cca_dbm']):
        raise ValueError('initial_cca_dbm must be finite')
    _action_space(c['cca_thresholds_dbm'])
    DQNConfig(**c['agent_config'])
    # Reuse WLAN, geometry, S and OU validations without requiring RAPSOVA-only
    # episode-count settings in the SR JSON. The common regression also needs
    # independent history/alpha columns, irrespective of duplicated AP rows.
    common = deepcopy(params)
    common['calibration'].update(classes='all', beta_3=4, beta_4=4)
    validate_wlan(common)
    return channels


def _sr_seed(params, channel, p, stream):
    channel_id = int.from_bytes(hashlib.sha256(str(channel).encode()).digest()[:4], 'little')
    return int(np.random.SeedSequence([params['seed'], channel_id, p, stream]).generate_state(1)[0])


def _state(agent):
    return {key: tensor.detach().cpu().clone() for key, tensor in agent.online_network.state_dict().items()}


class CalibrationSRController(ChannelSRController):
    """Shared SR behavior, with unconditional M-client FedAvg and episode records.

    Local optimizers, replay, epsilon clocks, radio histories, device rotation,
    mobility and queues continue across rounds. Only online/target weights are
    broadcast, exactly as in the existing SR federation implementation.
    """

    def __init__(self, scenario, *, seed):
        c = scenario['simulation_params']['calibration']
        channel = next(iter(scenario['simulation_params']['channel_freqs']))
        super().__init__(
            scenario, {channel: [0.]}, {channel: 0.}, agent_config=DQNConfig(**c['agent_config']),
            cca_thresholds_dbm=c['cca_thresholds_dbm'], initial_cca_dbm=c['initial_cca_dbm'],
            history_length=c['history_length'], downlink_fraction=c['downlink_fraction'],
            seed=seed, device='cpu', progress=False)
        self.channel = channel
        self.episode_length = c['episode_length']
        self.episode_buffers = {key: [] for key in self.agents}
        self.round_episodes = {key: [] for key in self.agents}
        self.round_records = []
        self.x1, self.x2 = 0., 0.
        self.end_time = scenario['stopping_time']

    def finish_slot(self, boundary, aps):
        if self.pending:
            slot, transitions = self.pending
            if boundary + 1e-12 >= (slot + 1) * self.dt:
                for ap_id, _, _, _, reward in transitions:
                    self.episode_buffers[ap_id].append(float(reward))
                    if len(self.episode_buffers[ap_id]) == self.episode_length:
                        self.round_episodes[ap_id].append(float(sum(self.episode_buffers[ap_id])))
                        self.episode_buffers[ap_id].clear()
        # All transitions finish before the parent's scheduled _federate call.
        super().finish_slot(boundary, aps)

    def _federate(self, slot, active):
        ids = sorted(self.agents)
        if set(ids) != active:
            raise RuntimeError('Every calibration AP must remain active for every round')
        rewards = np.asarray([self.round_episodes[i] for i in ids], float)
        if (rewards.shape != (len(ids), self.Q // self.episode_length)
                or any(self.episode_buffers.values()) or not np.isfinite(rewards).all()):
            raise RuntimeError('The SR round must contain complete finite episode rewards for every AP')
        global_agent = self.global_models[self.channel]
        record = {
            'round': len(self.round_records), 'slot': slot, 'time_s': float(slot * self.dt),
            'ap_ids': ids, 'X': [self.x1, self.x2, self.params['alpha_1'], self.params['alpha_7']],
            'episode_rewards': rewards.copy(),
            'initial_global_parameters': _state(global_agent),
            'local_parameters': {i: _state(self.agents[i]) for i in ids},
            'epsilons': {i: self.agents[i].epsilon for i in ids},
            'transition_counts': {i: self.agents[i].transition_count for i in ids},
            'optimizer_updates': {i: self.agents[i].update_count for i in ids},
        }
        # No threshold or eligibility filter: the pseudocode accepts all M.
        average_local_models([self.agents[i] for i in ids])
        _broadcast([global_agent], self.agents[ids[0]].online_network.state_dict())
        record['global_parameters'] = _state(global_agent)
        self.x1 = max(self.x1, float(rewards.max()))
        self.x2 = float(rewards.mean())
        record['outgoing_history'] = [self.x1, self.x2]
        self.global_scores[self.channel] = self.x2
        self.round_records.append(record)
        self.schedule.next_threshold(self.channel)
        for i in ids:
            self.round_episodes[i].clear()
            self.reward_sums[i], self.reward_counts[i] = 0., 0
            self.last_broadcast_updates[i] = self.agents[i].update_count


def _make_branch(params, channel, p):
    c = params['calibration']
    n, m = params['controller_capacity']
    rng = np.random.default_rng(_sr_seed(params, channel, p, 0))
    alpha_1, alpha_7 = c['parameter_pairs'][int(rng.integers(len(c['parameter_pairs'])))]
    try:
        geometry = generate_cluster_pairs(params, n, m, alpha_1, rng=rng)
    except ValueError as exc:
        raise ValueError(f'SR channel {channel}, breadth run {p + 1}: {exc}') from exc
    width, height = params['area_sides']
    field = HoldingTimeField.sample((0., width, 0., height), alpha_7,
                                     params['mobility_field_points'], rng=rng)
    k = int(rng.integers(len(geometry['pairs'])))
    pair = geometry['pairs'][k]
    runtime = deepcopy(params)
    runtime.update(alpha_1=alpha_1, alpha_7=alpha_7, sr_enabled=True,
                   sr_upload_frequency=c['Q'], channel_freqs={channel: params['channel_freqs'][channel]})
    slots = c['beta_2'] * c['Q']
    end = float(slots * params['sr_time_step'])
    with _seeded(_sr_seed(params, channel, p, 1)):
        aps = [AP(i, xy.copy(), [[0., np.inf]], params['channel_freqs'][channel],
                  **params['ap_base_params']) for i, xy in enumerate(pair['ap_positions'])]
        configure_python_radio(aps, runtime)
        stas = [STA(i, 0., np.inf, region, params['sta_base_params']['data_rates'], params['time_step'],
                    max_tx_power=params['sta_base_params'].get('max_tx_power', 20), trajectory_horizon=0,
                    alpha_6=params['alpha_6'], mobility_field=field)
                for i, region in enumerate(pair['sta_regions'])]
        # Generate exogenous motion chronologically before any action/replay RNG.
        t = 0.
        while t < end:
            t = min(min(sta.next_mobility_time for sta in stas), end)
            for sta in stas:
                sta.ensure_position_at(t)
    scenario = {'simulation_params': runtime, 'sr_schedule_version': SR_SCHEDULE_VERSION,
                'sr_agents': {ap.ap_id: {'mdp_class': channel} for ap in aps},
                'sr_decision_times_dict': {s * params['sr_time_step']: tuple(range(m)) for s in range(slots)},
                'stopping_time': end}
    controller = CalibrationSRController(scenario, seed=_sr_seed(params, channel, p, 2))
    return {'alpha_1': alpha_1, 'alpha_7': alpha_7, 'geometry': geometry, 'cluster_index': k,
            'field': field, 'controller': controller,
            'association_environment': Cluster_Environment(stas, aps, beta=params['beta']),
            'rounds': controller.round_records}


def _train_round(branch, q):
    controller, env = branch['controller'], branch['association_environment']
    if len(controller.round_records) != q or controller.last_finished_slot != q * controller.Q - 1:
        raise RuntimeError('SR rounds must continue from the exact preceding slot')
    for slot in range(q * controller.Q, (q + 1) * controller.Q):
        t = slot * controller.dt
        association = env.get_max_rssi_association_matrix(t)
        for i, sta in enumerate(env.stas):
            sta.assign_to_ap(env.aps[int(association[i].argmax())], t)
        for ap in env.aps:
            ap.update_load()
        # All AP choices share ONE radio step; every resulting transition is
        # committed at the slot end, then the final-slot updates are averaged.
        controller(t, env.stas, env.aps)
        controller.finish_slot((slot + 1) * controller.dt, env.aps)
    if len(controller.round_records) != q + 1:
        raise RuntimeError('The SR aggregation boundary was not completed')
    # Completed rewards/models are retained in round_records. The streaming
    # radio and client states suffice to resume; drop redundant per-slot logs.
    controller.history.clear()
    controller.reward_history.clear()
    return controller.round_records[q]


def _sr_signature(params, channel):
    base, dependencies = _signature(params, (channel,))
    digest = hashlib.sha256((SCHEMA + base).encode())
    for path in sorted((PROJECT_ROOT / 'spatial_reuse_dqn').glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest(), dependencies


def _calibrate_channel(params, channel, directory, progress):
    c = params['calibration']
    signature, dependencies = _sr_signature(params, channel)
    destination = directory / f'channel_{channel}' / signature
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / 'checkpoint.pkl'
    if checkpoint_path.exists():
        with checkpoint_path.open('rb') as handle:
            checkpoint = pickle.load(handle)
        if checkpoint['signature'] != signature:
            raise ValueError('SR checkpoint signature mismatch')
    else:
        checkpoint = {'schema': SCHEMA, 'signature': signature, 'channel': channel,
                      'parameters': deepcopy(params), 'dependencies': dependencies, 'branches': []}
    for index in trange(c['beta_1'] * c['beta_2'], desc=f'SR channel {channel}', unit='round', disable=not progress):
        p, q = divmod(index, c['beta_2'])
        if len(checkpoint['branches']) == p:
            checkpoint['branches'].append(_make_branch(params, channel, p))
            _save_checkpoint(checkpoint_path, checkpoint)
        branch = checkpoint['branches'][p]
        if len(branch['rounds']) == q:
            _train_round(branch, q)
            # Include the full local learning/radio state before fitting so a
            # failed OU fit never requires repeating this round's training.
            _save_checkpoint(checkpoint_path, checkpoint)
        record = branch['rounds'][q]
        fits = record.setdefault('ou_fits', {})
        exclusions = record.setdefault('ou_exclusions', {})
        for i, ap_id in enumerate(record['ap_ids']):
            if ap_id not in fits and ap_id not in exclusions:
                try:
                    fits[ap_id] = fit_ou(record['episode_rewards'][i], c.get('ou'))
                except ConstantRewardsError:
                    # An idle AP can legitimately have zero throughput all round.
                    # Keep its training, upload and raw rewards; there is no
                    # identifiable positive log-OU target to regress for this row.
                    rewards = np.asarray(record['episode_rewards'][i], float)
                    exclusions[ap_id] = {
                        'reason': 'constant_episode_rewards',
                        'samples': len(rewards),
                        'minimum_reward': float(rewards.min()),
                        'maximum_reward': float(rewards.max()),
                    }
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError(f'SR OU fit failed: channel {channel}, breadth {p+1}, '
                                       f'round {q+1}, AP {ap_id}. Training is saved at {checkpoint_path}. '
                                       f'No sample was removed or perturbed. {exc}') from exc
                _save_checkpoint(checkpoint_path, checkpoint)
    records = [r for b in checkpoint['branches'] for r in b['rounds']]
    x, y, row_ids, excluded_rows = [], [], [], []
    for p, b in enumerate(checkpoint['branches']):
        for q, r in enumerate(b['rounds']):
            for i, ap_id in enumerate(r['ap_ids']):
                if ap_id in r.get('ou_exclusions', {}):
                    excluded_rows.append({'breadth': p, 'round': q, 'ap_id': ap_id,
                                          **r['ou_exclusions'][ap_id]})
                    continue
                x.append(r['X'])  # Same incoming history for all simultaneous APs.
                y.append([*r['ou_fits'][ap_id]['log_parameters'], r['episode_rewards'][i, 0]])
                row_ids.append([p, q, ap_id])
    if len(x) <= 4:
        raise ValueError(f'Only {len(x)} identifiable SR AP-round rows remain after excluding '
                         f'{len(excluded_rows)} constant series. Need more than four usable rows '
                         f'and an identifiable design to fit Xi. All training is saved at {checkpoint_path}.')
    fitted = regress_calibration(x, y)
    fitted.update({'schema': SCHEMA, 'signature': signature, 'channel': channel,
                   'architecture': c['agent_config']['architecture'], 'row_ids': np.asarray(row_ids, int),
                   'excluded_rows': excluded_rows,
                   'total_ap_rounds': len(row_ids) + len(excluded_rows),
                   'output_directory': str(destination), 'checkpoint_path': str(checkpoint_path),
                   'ou_boundary_fits': sum(any(f['at_positive_floor']) for r in records for f in r['ou_fits'].values())})
    for name in ('Xi', 'Sigma'):
        np.savetxt(destination / f'{name}.csv', fitted[name], delimiter=',',
                   header=','.join(fitted['target_names']), comments='')
    np.savez_compressed(destination / 'calibration.npz',
                        **{key: fitted[key] for key in ('Xi', 'Sigma', 'X', 'Y', 'residuals', 'row_ids')})
    metadata = {key: value for key, value in fitted.items() if not isinstance(value, np.ndarray)}
    metadata.update({'parameters': params, 'dependencies': dependencies,
                     'checkpoint_recovery': checkpoint.get('recovered_from'),
                     'constant_reward_handling': 'Retain raw rewards, histories and FedAvg; exclude only nonidentifiable OU regression rows',
                     'regression': 'Y = X @ Xi (no intercept)',
                     'Sigma_estimator': 'residual.T @ residual / (number_of_AP_rows - rank(X))',
                     'row_ids_columns': ['breadth', 'round', 'ap_id'],
                     'reward_samples': 'raw cumulative rewards per completed episode; no running prefix sum',
                     'dt_episodes': 1., 'samples_per_AP_round': c['Q'] // c['episode_length'],
                     'prediction': '[zeta1,zeta2,zeta3] = exp((x @ Xi)[:3]); r1 = (x @ Xi)[3]'})
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    return fitted


def run_calibration(parameters_path, *, output_directory=None, progress=True):
    """Calibrate selected channels, resuming exact cached rounds, Python/CPU only."""
    path = Path(parameters_path).resolve()
    params = load_parameters(path)
    channels = validate_parameters(params)
    directory = Path(output_directory) if output_directory is not None else path.parent / 'Results' / 'SR'
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(params['calibration']['cpu_threads'])
        return {ch: _calibrate_channel(params, ch, directory, progress) for ch in channels}
    finally:
        torch.set_num_threads(previous_threads)

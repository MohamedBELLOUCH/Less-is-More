"""Real/SR-Xi diagnostics on a generated, mobile, on/off channel-38 WLAN.

Reuse the existing InstL DQA, upload gate, FedAvg and shared metrics. The surrogate
does not train, read measured rewards, or use the real run's upload decisions.
For score windows that cut an episode, its predicted cumulative reward is spread
uniformly over episode_length active slots. This is an explicit approximation,
not an additional calibrated within-episode model.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from numbers import Integral
from pathlib import Path
from project_paths import PROJECT_ROOT, source_directory, source_name
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import trange

from experiment_analysis.coexistence_sr import CoexistenceSRController
from experiment_analysis.paper_metrics import class_paper_metrics
from experiment_analysis.learning_performance import MetricRewardBatch
from experiment_analysis.transfer_learning import _seeded
from experiment_cache import training_signature, load_or_train
from python_radio import configure_python_radio
from spatial_reuse_dqn.agent import InstantDQNAgent
from spatial_reuse_dqn.config import DQNConfig
from spatial_reuse_dqn.scheduling import SRThresholdSchedule, SR_SCHEDULE_VERSION
from utils import basic_association_decision
from . import sr
from .prediction import simulate_rewards_from_xi
from .rapsova import PROJECT_ROOT


@contextmanager
def cpu_threads(count):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(count)
        yield
    finally:
        torch.set_num_threads(previous)


def parameters(path, channel='38', *, duration=1000.):
    """Use SR's JSON for both calibration and evaluation, with its ONE alpha pair."""
    params = sr.load_parameters(path)
    channel = next((key for key in params['channel_freqs'] if str(key) == str(channel)), None)
    if channel is None:
        raise ValueError('The requested SR channel is not configured')
    pairs = params['calibration']['parameter_pairs']
    if len(pairs) != 1:
        raise ValueError('SR diagnostics require exactly one fixed (alpha_1, alpha_7) pair')
    if isinstance(duration, bool) or not np.isfinite(duration) or duration <= 0:
        raise ValueError('SR scenario duration must be positive finite seconds')
    params.update(alpha_1=pairs[0][0], alpha_7=pairs[0][1],
                  channel_freqs={channel: params['channel_freqs'][channel]},
                  sr_enabled=True, sr_upload_frequency=params['calibration']['Q'],
                  simulation_time_horizon=float(duration))
    params['calibration']['channels'] = [channel]
    return params


def options_from_parameters(params):
    c = params['calibration']
    return {key: deepcopy(c[key]) for key in ('episode_length', 'history_length',
        'agent_config', 'cca_thresholds_dbm', 'initial_cca_dbm', 'downlink_fraction')}


def calibrate(params, breadth, depth, output_directory):
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
           for v in (breadth, depth)):
        raise ValueError('SR calibration breadth and depth must be integers')
    params = deepcopy(params)
    params['calibration'].update(beta_1=int(breadth), beta_2=int(depth))
    sr.validate_parameters(params)
    folder = Path(output_directory)
    serialized = json.dumps(params, sort_keys=True, indent=2, allow_nan=False)
    inputs = folder / 'Inputs' / (hashlib.sha256(serialized.encode()).hexdigest() + '.json')
    inputs.parent.mkdir(parents=True, exist_ok=True)
    inputs.write_text(serialized + '\n', encoding='utf-8')
    channel = next(iter(params['channel_freqs']))
    return sr.run_calibration(inputs, output_directory=folder / 'Calibration',
                              progress=True)[channel]['Xi'].copy()


def through_horizon(scenario, channel, horizon):
    """End immediately after round H+1, including empty or rejected rounds."""
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, Integral) or horizon < 0:
        raise ValueError('SR horizon must be a nonnegative integer')
    params = scenario['simulation_params']
    if (scenario.get('sr_schedule_version') != SR_SCHEDULE_VERSION
            or set(params['channel_freqs']) != {channel}
            or any(item['mdp_class'] != channel for item in scenario['sr_agents'].values())):
        raise ValueError('Generate a single-channel SR scenario with the requested channel')
    q, dt = params['sr_upload_frequency'], params['sr_time_step']
    end = (int(horizon) + 1) * q * dt
    if scenario['stopping_time'] + 1e-12 < end:
        raise ValueError(f'The scenario must cover {end:g}s to exceed SR horizon {horizon}')
    slots = sorted(t for t in scenario['sr_decision_times_dict'] if t + dt <= end + 1e-12)
    if len(slots) != (horizon + 1) * q or not np.allclose(
            slots, np.arange(len(slots)) * dt, rtol=0, atol=1e-10):
        raise ValueError('The SR trace must contain every complete slot from zero to the cutoff')
    result = dict(scenario)
    result['decision_times_dict'] = {t: ids for t, ids in scenario['decision_times_dict'].items()
                                     if t <= end + 1e-12}
    result['sr_decision_times_dict'] = {t: scenario['sr_decision_times_dict'][t] for t in slots}
    result['sr_diagnostic_end'] = float(end)
    return result, dict(channel=channel, triggering_horizon=int(horizon),
                        triggering_events=int(horizon) + 1, training_steps=len(slots),
                        training_end_time=float(end))


def _validate(scenario, sequence):
    params = scenario['simulation_params']
    sr.validate_parameters(params)
    if len(params['channel_freqs']) != 1:
        raise ValueError('SR diagnostic requires exactly one channel')
    channel = next(iter(params['channel_freqs']))
    if 'sr_diagnostic_end' not in scenario:
        raise ValueError('Select a complete SR aggregation horizon with through_horizon first')
    times = sorted(scenario['sr_decision_times_dict'])
    q = params['sr_upload_frequency']
    if not times or len(times) % q:
        raise ValueError('SR diagnostics require complete aggregation rounds')
    values = SRThresholdSchedule(params, {channel: sequence}, {channel: 0.}).sequences[channel]
    if len(values) != len(times) // q:
        raise ValueError(f'Expected {len(times)//q} thresholds, one per SR aggregation round')
    if q != params['calibration']['Q']:
        raise ValueError('SR evaluation and calibration must use the same round length Q')
    return channel, times, values


def _result(channel, weights, history, events, end, steps, mode, *, test=False):
    qdb = SimpleNamespace(QDB={(channel,): [[weights, 0.]]})
    result = dict(target_class=(channel,), qdb=qdb, history=history,
                  qdb_quality_history=[{'time': 0., 'Q_QDB': 0.}] + [
                      {'time': e['time'], 'Q_QDB': e['global_score']} for e in events],
                  sr_federation_events=events, training_end_time=end,
                  training_steps=steps, mode=mode, learning_performance_test=bool(test))
    result['paper_metrics'] = class_paper_metrics(result)
    result['metrics'] = (result['paper_metrics']['total_overhead_bytes'],
                         result['paper_metrics']['learning_performance'])
    return result


def _associate(stas, aps, t):
    for sta in stas:
        if sta.connected_ap is not None and (not sta.is_active(t) or not sta.connected_ap.is_active(t)):
            sta.assign_to_ap(None, t)
    basic_association_decision([s for s in stas if s.is_active(t)],
                               [a for a in aps if a.is_active(t)], t)
    for ap in aps:
        ap.update_load()


def run_real(scenario, sequence, *, seed=42, cache_directory=None, progress_bar=None,
             progress=True, return_details=False, simulation_duration=None):
    """Existing SR training with max-RSSI everywhere; cache final channel models."""
    channel, times, sequence = _validate(scenario, sequence)
    from scenario_duration import simulation_prefix, training_duration_metadata
    scenario = simulation_prefix(scenario, simulation_duration)
    if simulation_duration is not None:
        times = [t for t in times if t in scenario['sr_decision_times_dict']]
        if not times:
            raise ValueError('simulation_duration must contain a complete SR slot')
        scenario = dict(scenario, sr_diagnostic_end=round((times[-1] + scenario['simulation_params']['sr_time_step'])*1e9)/1e9)
    params = scenario['simulation_params']
    if progress_bar is not None and (progress_bar.total != len(times) or progress_bar.n != 0):
        raise ValueError('SR progress bar must start at zero and count complete SR slots')

    def execute():
        with _seeded(seed):
            stas, aps = deepcopy((scenario['STAs'], scenario['APs']))
            configure_python_radio(aps, params)
            controller = CoexistenceSRController(scenario, 0., options=options_from_parameters(params), seed=seed)
            controller.schedule = SRThresholdSchedule(params, {channel: sequence}, {channel: 0.})
            controller.end_time = scenario['sr_diagnostic_end']
            if progress_bar is not None:
                progress_bar.set_postfix_str('training', refresh=True)
            for i in trange(len(times), desc=f'SR {channel} training', unit='slot',
                            disable=not progress or progress_bar is not None):
                t = times[i]
                controller.before_event(t, stas, aps)
                _associate(stas, aps, t)
                controller.after_event(t, stas, aps)
                # Commit this slot before advancing the progress counter. Do not
                # open another slot at the final (H+1)-round boundary.
                controller.before_event((i + 1) * controller.dt, stas, aps)
                controller.history.clear()
                controller.reward_history.clear()
                if progress_bar is not None:
                    progress_bar.update(1)
            result = _result(channel, controller.snapshot().get(channel, {}), controller.paper_history,
                             controller.federation_events, controller.end_time, len(times), 'real SR')
            result.update(seed=seed, threshold_sequence=sequence,
                          simulation_parameters=deepcopy(params), sr_agent_config=controller.config)
            result.update(training_duration_metadata(scenario))
            return result

    with cpu_threads(params['calibration']['cpu_threads']):
        if cache_directory is None:
            result = execute()
        else:
            signature = training_signature(scenario, params, (channel,), threshold=0., omega=0.,
                max_steps=None, fixed_cca_dbm=params['calibration']['initial_cca_dbm'], seed=seed,
                project_root=PROJECT_ROOT, functions=(run_real,))
            signature.update(training_steps=len(times), threshold_sequence=sequence,
                sr_diagnostic_sources={source_name(p, PROJECT_ROOT): hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in ('model_calibration', 'experiment_analysis')
                    for p in sorted(source_directory(PROJECT_ROOT, folder).glob('*.py'))})
            result = load_or_train(signature, cache_directory, execute)
    if progress_bar is not None and result.get('training_cache_hit'):
        progress_bar.set_postfix_str('cached; no retraining', refresh=True)
        progress_bar.update(result['training_steps'])
    return result if return_details else result['metrics']


def build_activity_trace(scenario, times, *, progress=True):
    """Shared exogenous AP/BSS activity, allowing all channels in one scenario.

    Max-RSSI is applied over the original network before selecting any channel.
    Derive this mask once and reuse it; no SR decisions or rewards are measured.
    """
    stas, aps = deepcopy((scenario['STAs'], scenario['APs']))
    configure_python_radio(aps, scenario['simulation_params'])
    ids = sorted(scenario['sr_agents'])
    by_id = {ap.ap_id: ap for ap in aps}
    active = np.zeros((len(times), len(ids)), dtype=bool)
    traffic = np.zeros_like(active)
    dt = scenario['simulation_params']['sr_time_step']
    boundary_active = np.zeros_like(active)
    for slot in trange(len(times), desc='SR exogenous trace', unit='slot', disable=not progress):
        t = times[slot]
        _associate(stas, aps, t)
        owners = {s.connected_ap.ap_id for s in stas if s.is_active(t) and s.connected_ap is not None}
        for j, ap_id in enumerate(ids):
            active[slot, j] = ap_id in scenario['sr_decision_times_dict'][t]
            traffic[slot, j] = ap_id in owners
            boundary_active[slot, j] = by_id[ap_id].is_active((slot + 1) * dt)
    return dict(ids=ids, active=active, traffic=traffic,
                boundary_active=boundary_active, times=np.asarray(times),
                # Validated when reused; no real training data enters this trace.
                source_id=id(scenario))


def build_trace(scenario, *, progress=True, simulation_duration=None):
    """Single-channel diagnostic trace, retaining the original validation."""
    channel, times, _ = _validate(scenario, np.zeros(
        len(scenario['sr_decision_times_dict']) // scenario['simulation_params']['sr_upload_frequency']))
    _, times, _ = _prediction_window(scenario, times, simulation_duration)
    return dict(build_activity_trace(scenario, times, progress=progress), channel=channel)


def _prediction_window(scenario, times, simulation_duration):
    from scenario_duration import simulation_prefix
    limited = simulation_prefix(scenario, simulation_duration)
    if simulation_duration is None:
        return limited, times, scenario['sr_diagnostic_end']
    times = [t for t in times if t in limited['sr_decision_times_dict']]
    if not times:
        raise ValueError('simulation_duration must contain a complete SR slot')
    end = round((times[-1] + scenario['simulation_params']['sr_time_step']) * 1e9) / 1e9
    return limited, times, end


def run_prediction(scenario, Xi, sequence, *, trace=None, seed=2042,
                   progress=True, return_details=False, threshold_callback=None, upload_callback=None,
                   simulation_duration=None, residual_covariance=None, test=False, reward_bounds=None,
                   always_upload=False):
    """Replay autonomous per-AP OU episodes and the existing SR upload semantics.

    The maximum-reward feature uses every completed channel update (paper
    Eqs. 33 and 41). Local quality follows the downloaded model and subsequent
    local rounds; accepted clients' qualities combine at FedAvg. Zero allows
    all optimizer-eligible clients; positive thresholds compare raw mean slot
    reward since the last download with the previous global score. Rejections
    retain that score window, optimizer counters and local history. Reactivation
    downloads/reset scores; partial reporting episodes, like CoexistenceSRController,
    continue across rounds/downloads. Empty BSS slots have zero offered traffic.
    """
    if type(always_upload) is not bool:
        raise ValueError('always_upload must be True or False')
    channel, times, sequence = _validate(scenario, sequence)
    full_times = times
    limited, times, end = _prediction_window(scenario, times, simulation_duration)
    matrix = np.asarray(Xi, float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('SR Xi must be a finite 4x4 matrix')
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError('Prediction seed must be an integer in [0, 2**32)')
    from spatial_reuse_dqn.participation import sr_participation_enabled
    if not sr_participation_enabled(scenario):
        from scenario_duration import training_duration_metadata
        result = _result(channel, {}, [], [], end, len(times), 'Xi SR', test=test)
        result.update(training_duration_metadata(limited), sr_enabled=False)
        return result if return_details else result['metrics']
    trace = (dict(build_activity_trace(scenario, times, progress=progress), channel=channel)
             if trace is None else trace)
    if (trace['source_id'] != id(scenario) or trace['channel'] != channel
            or not (np.array_equal(trace['times'], times) or np.array_equal(trace['times'], full_times))):
        raise ValueError('The SR exogenous trace belongs to a different scenario; rebuild it')
    trace = dict(trace, **{name: trace[name][:len(times)]
                          for name in ('times', 'active', 'traffic', 'boundary_active')})
    params, ids = scenario['simulation_params'], trace['ids']
    c = params['calibration']
    q, length, dt = params['sr_upload_frequency'], c['episode_length'], params['sr_time_step']
    config = replace(DQNConfig(**c['agent_config']), observation_dim=c['history_length'],
                     action_count=len(c['cca_thresholds_dbm']), action_values=tuple(c['cca_thresholds_dbm']))
    # Only allocate a correctly shaped payload; this network is never trained or
    # used for inference and the returned mode explicitly marks it as a surrogate.
    with cpu_threads(c['cpu_threads']):
        agent = InstantDQNAgent(config, device='cpu')
    weights = {k: v.detach().clone() for k, v in agent.online_network.state_dict().items()}
    clients = [dict(transitions=0, last_download_updates=0, score_sum=0., score_count=0,
                    episode_sum=0., episode_count=0, round_rewards=[], x2=0.,
                    forecast=None, forecast_index=0, forecast_slots=0, segment=0,
                    forecast_round=-1) for _ in ids]
    global_score = global_x2 = best_completed_reward = 0.
    history, events = [], []
    previous = np.zeros(len(ids), bool)
    prediction_options = {} if residual_covariance is None else {'residual_covariance': residual_covariance}
    from .prediction_limits import limit_audit, record_limits
    if reward_bounds is not None and not test:
        raise ValueError('Bounded diagnostic forecasts are restricted to TEST mode')
    audit = limit_audit(reward_bounds)
    if reward_bounds is not None:
        prediction_options['reward_bounds'] = reward_bounds

    def updates(client):
        return max(0, client['transitions'] - config.batch_size + 1)

    def download(client):
        client.update(last_download_updates=updates(client), score_sum=0., score_count=0,
                      x2=global_x2, forecast=None, forecast_slots=0)

    for slot in trange(len(times), desc=f'SR {channel} Xi replay', unit='slot', disable=not progress):
        round_index = slot // q
        active = trace['active'][slot]
        for j in np.flatnonzero(active):
            client = clients[j]
            if not previous[j]:
                download(client)
            if client['forecast'] is None or client['forecast_round'] != round_index:
                features = [best_completed_reward, client['x2'], params['alpha_1'], params['alpha_7']]
                # One OU series per uninterrupted local segment of a round.
                count = (min(q - slot % q, len(times) - slot) + length - 1) // length
                forecast = simulate_rewards_from_xi(matrix, features, count, n_paths=1,
                    seed=np.random.SeedSequence([seed, round_index, j, client['segment']]),
                    **prediction_options)
                client['forecast'] = forecast['paths'][0]
                record_limits(audit, forecast, ap_id=int(ids[j]), time=float(slot * dt),
                              round=round_index + 1, features=list(map(float, features)))
                client.update(forecast_index=0, forecast_slots=0, forecast_round=round_index,
                              segment=client['segment'] + 1)
            reward = (float(client['forecast'][client['forecast_index']]) / length
                      if trace['traffic'][slot, j] else 0.)
            client['forecast_slots'] += 1
            if client['forecast_slots'] == length:
                client['forecast_index'] += 1
                client['forecast_slots'] = 0
            client['transitions'] += 1
            client['score_sum'] += reward
            client['score_count'] += 1
            client['episode_sum'] += reward
            client['episode_count'] += 1
            if client['episode_count'] == length:
                client['round_rewards'].append(client['episode_sum'])
                client.update(episode_sum=0., episode_count=0)
        previous = active.copy()
        if (slot + 1) % q:
            continue
        boundary_active = trace['boundary_active'][slot]
        candidates = [j for j, cl in enumerate(clients) if boundary_active[j] and active[j]
                      and updates(cl) > cl['last_download_updates'] and cl['score_count'] > 0]
        scores = {j: clients[j]['score_sum'] / clients[j]['score_count'] for j in candidates}
        threshold = sequence[round_index]
        if threshold_callback is not None:
            threshold = float(threshold_callback(channel, (slot+1)*dt,
                MetricRewardBatch([np.asarray(c['round_rewards'], float) for c in clients],
                    ids, [j in candidates for j in range(len(clients))]), weights))
            if not np.isfinite(threshold):
                raise ValueError('The online threshold must be finite')
        before = global_score
        accepted = [j for j in candidates if always_upload or threshold == 0. or scores[j] - before > threshold]
        for j, client in enumerate(clients):
            rewards = np.asarray(client['round_rewards'], float)
            if len(rewards):
                client['x2'] = float(rewards.mean())
                best_completed_reward = max(best_completed_reward, float(rewards.max()))
            history.append(dict(MDP_class=(channel,), scheduled_upload_reached=True,
                scheduled_upload_time=(slot + 1) * dt, ap_id=ids[j],
                upload_gate_passed=j in accepted, cumulative_rewards=rewards, metric_candidate=j in candidates))
            client['round_rewards'] = []
        if accepted:
            global_score = float(np.mean([scores[j] for j in accepted]))
            global_x2 = float(np.mean([clients[j]['x2'] for j in accepted]))
            for j in np.flatnonzero(boundary_active):
                download(clients[j])
        events.append(dict(slot=slot + 1, time=(slot + 1) * dt, channel=channel,
            round=round_index + 1, threshold=float('-inf') if always_upload else threshold,
            candidates=tuple(ids[j] for j in candidates), accepted=tuple(ids[j] for j in accepted),
            local_scores={ids[j]: score for j, score in scores.items()},
            previous_global_score=before, global_score=global_score))
        if upload_callback is not None:
            upload_callback(channel, (slot+1)*dt, [j in accepted for j in range(len(clients))])
    result = _result(channel, weights, history, events, end, len(times), 'Xi SR', test=test)
    from scenario_duration import training_duration_metadata
    result.update(training_duration_metadata(limited))
    result['approximation'] = 'OU episode totals spread uniformly across active slots; empty-BSS slots zero'
    result['reward_history_reference'] = 'all completed class updates (paper Eqs. 33 and 41)'
    if audit is not None:
        result['prediction_reward_limits'] = audit
    return result if return_details else result['metrics']

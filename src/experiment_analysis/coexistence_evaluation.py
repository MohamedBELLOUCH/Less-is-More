"""Frozen RAPSOVA/SR evaluation on the final window of a saved deployment."""
from copy import copy, deepcopy
from types import SimpleNamespace

import numpy as np
import torch
from tqdm.auto import tqdm

from network_evaluation import _cluster_partitions, _cluster_fairness, _frozen_agent
from ns3_backend.client import Session
from ns3_backend.environment import Ns3ClusterEnvironment, sync_node_graph
from ns3_backend.experiment import _fallback
from ns3_backend.scenario import prepare_scenario, demands_at, ns_time
from response_timing import regular_grid_times, is_grid_time
from .multiclass_evaluation import FrozenChannels
from spatial_reuse_dqn.participation import sr_participation_enabled
from spatial_reuse_dqn.model_cache import cached_evaluation_view
from spatial_reuse_dqn.scheduling import ap_channel
from .transfer_learning import _seeded


def scenario_tail(scenario, params, *, duration=10., end_time=None):
    """Rebase the last window to zero without resampling any physical events or demands.

    All policies start with empty packet queues and native association procedures.
    Source timestamps, partitions and RAPSOVA response phases are retained.
    """
    end = float(scenario['generated_duration'] if end_time is None else end_time)
    if not np.isfinite(end) or not 0 < end <= scenario['generated_duration']:
        raise ValueError('The evaluation end must lie within the saved deployment')
    dt = float(params['time_step'])
    start = end - float(duration)
    if (isinstance(duration, bool) or not np.isfinite(duration) or duration <= 0
            or start < 0 or not is_grid_time(start, dt) or not is_grid_time(duration, dt)):
        raise ValueError('The evaluation window must fit the scenario and contain whole base slots')
    if not np.isclose(dt, params['sr_time_step']):
        raise ValueError('RAPSOVA measurements and SR must share the base grid')
    offset, stop = ns_time(end) - ns_time(duration), ns_time(end)
    start = offset / 1e9
    def local_time(t):
        return (ns_time(t) - offset) / 1e9
    seed = scenario['experiment_seed']
    source = prepare_scenario(scenario, seed)
    original_times = sorted(source['decision_times_dict'])
    decisions = {0: [], ns_time(duration): []}
    for t in original_times:
        stamp = ns_time(t)
        if offset <= stamp <= stop:
            decisions.setdefault(stamp - offset, []).extend(source['decision_times_dict'][t])
    stamps = sorted(decisions)
    local_index = {stamp: i for i, stamp in enumerate(stamps)}
    aps = []
    for original in source['APs']:
        intervals = [(local_time(max(a, start)), local_time(min(b, end)))
                     for a, b in original.activation_durations if a < end and b > start]
        if not intervals:
            continue
        ap = copy(original)
        ap.position = np.asarray(original.position).copy()
        ap.activation_durations = np.asarray(intervals, float)
        ap.connected_stas, ap.load = [], 0
        history = {}
        for index, cluster in sorted(original.cluster_membership_history.items()):
            stamp = ns_time(original_times[index])
            if stamp <= offset:
                history[0] = cluster
            elif stamp <= stop:
                history[local_index[stamp - offset]] = cluster
        ap.cluster_membership_history = history
        aps.append(ap)
    stas = []
    for original in source['STAs']:
        birth, death = original.arrival_time, original.arrival_time + original.sojourn_period
        if birth >= end or death <= start:
            continue
        if getattr(original, '_mobility', None) is None:
            raise ValueError('Final-window replay requires the saved grid-mobility trajectories')
        sta = copy(original)
        absolute_birth = max(birth, start)
        sta.arrival_time = local_time(absolute_birth)
        sta.sojourn_period = local_time(min(death, end)) - sta.arrival_time
        trajectory = {sta.arrival_time: original.get_position(absolute_birth).copy()}
        trajectory.update({local_time(t): np.asarray(xy).copy() for t, xy in original.trajectory.items()
                           if absolute_birth < t <= min(death, end)})
        sta._mobility = copy(original._mobility)
        sta._mobility.times = sorted(trajectory)
        sta._mobility.trajectory = trajectory
        sta._mobility.next_jump = (local_time(original._mobility.next_jump)
                                  if np.isfinite(original._mobility.next_jump) else np.inf)
        sta.trajectory, sta.position = trajectory, trajectory[sta.arrival_time].copy()
        sta.connected_ap, sta.closest_AP = None, None
        sta.association_history, sta.current_rssi, sta.current_snr = [], 0., 0.
        stas.append(sta)
    templates = {}
    for key, original in source['subcontrollers_agents'].items():
        membership_end = getattr(original, 'membership_end_time', original.upload_instant)
        if original.first_decision_time >= end or membership_end <= start:
            continue
        templates[key] = SimpleNamespace(
            MDP_class=tuple(original.MDP_class), controlled_stas=list(original.controlled_stas),
            controlled_aps=list(original.controlled_aps),
            first_decision_time=local_time(original.first_decision_time),
            membership_end_time=local_time(membership_end), upload_instant=local_time(original.upload_instant))
        # Initialize an already-active visit with its frozen policy at the window boundary.
        if original.first_decision_time <= start < membership_end and key not in decisions[0]:
            decisions[0].append(key)
    window = {'STAs': stas, 'APs': aps, 'simulation_params': deepcopy(params),
              'decision_times_dict': {stamp / 1e9: list(dict.fromkeys(decisions[stamp])) for stamp in stamps},
              'subcontrollers_agents': templates, 'experiment_seed': seed,
              'generated_duration': float(duration), 'stopping_time': float(duration),
              'source_start_time': start, 'source_end_time': end,
              'initial_packet_state': 'empty queues; native association procedures'}
    window = prepare_scenario(window, seed)
    first, count = int(round(start / dt)), int(round(duration / dt)) + 1
    window['ns3_demand_history']['rates_mbps'] = {
        sta.sta_id: source['ns3_demand_history']['rates_mbps'][sta.sta_id][first:first + count].copy()
        for sta in stas}
    return window


def evaluate_scenario_tail(result, scenario, params, *, duration=10., seed=1042, progress=True,
                           target_classes=None, sr_cache_dir=None):
    """Run frozen committed models on the original deployment's final packet window."""
    if params.get('radio_backend') != 'ns3':
        raise ValueError('The paper final-window evaluation requires EVALUATION_BACKEND="ns3"')
    if not 0 < result['training_end_time'] <= scenario['generated_duration']:
        raise ValueError('Training end must lie within the saved deployment')
    if getattr(result['qdb'], 'approximate_rewards', True):
        raise ValueError('Frozen evaluation requires genuinely trained QDB models')
    if result['simulation_parameters']['channel_freqs'] != params['channel_freqs']:
        raise ValueError('Evaluation channels must match training')
    policy = cached_evaluation_view(result, params, cache_dir=sr_cache_dir)
    use_sr = policy[1] is not None or sr_participation_enabled(result)
    window_params = deepcopy(params)
    participation = result.get('sr_participation')
    if participation is not None:
        if participation != scenario.get('sr_participation'):
            raise ValueError('Frozen evaluation must use the same sampled APs as training')
        window_params['ns3']['cca_sensitivity_dbm'] = params['fixed_cca_dbm']
    else:
        window_params['ns3']['cca_sensitivity_dbm'] = result.get(
            'initial_cca_dbm', -82. if result['sr_enabled'] else params.get('fixed_cca_dbm', -82.))
    window = scenario_tail(scenario, window_params, duration=duration, end_time=result['training_end_time'])
    dt = params['time_step']
    times = np.asarray(regular_grid_times(0., duration, dt))
    measure_stamps = {ns_time(t): i for i, t in enumerate(times)}
    clock = {ns_time(t): t for t in window['decision_times_dict']}
    clock.update({ns_time(t): float(t) for t in times})
    clock[ns_time(duration)] = duration
    classes = ({tuple(result['target_class'])} if target_classes is None else set(map(tuple, target_classes)))
    templates = {key: value for key, value in window['subcontrollers_agents'].items()
                 if result['rapsova_enabled'] and value.MDP_class in classes}
    due = {ns_time(t): keys for t, keys in window['decision_times_dict'].items()}
    master_times = sorted(window['decision_times_dict'])
    partitions = _cluster_partitions(window, times, 0)
    stas, aps = window['STAs'], window['APs']
    sta_index = {sta.sta_id: i for i, sta in enumerate(stas)}
    ap_index = {ap.ap_id: i for i, ap in enumerate(aps)}
    by_sta, by_ap = {s.sta_id: s for s in stas}, {a.ap_id: a for a in aps}
    count = len(times)
    capacities, rates = np.zeros((count, len(stas))), np.zeros((count, len(stas)))
    active_mask = np.zeros((count, len(stas)), bool)
    loads = np.zeros((count, len(aps)))
    fairness = np.full(count, np.nan)
    counters = np.zeros((count + 1, len(stas)))
    associations = np.full((count, len(stas)), -1, int)
    inference_history, cluster_fairness = [], []
    with _seeded(seed), torch.no_grad(), Session(window, seed) as session:
        sr = FrozenChannels(result, params, policy=policy) if use_sr else None
        environments, agents = {}, {}
        description = result.get('configuration_name', 'Frozen multiclass' if target_classes is not None
                                  else f"Frozen {result['thresholds']}")
        for stamp in tqdm(sorted(clock), desc=description,
                          unit='event', disable=not progress):
            t = stamp / 1e9
            session.advance(t)
            sync_node_graph(stas, aps, session)
            if stamp == ns_time(duration):
                counters[-1] = session.snapshot['delivered_bytes']
                break
            active_stas = [s for s in stas if s.is_active(t)]
            active_aps = [a for a in aps if a.is_active(t)]
            assignments, selected = {}, {}
            if stamp in measure_stamps:
                assignments.update(_fallback(window, templates, session, t, master_times))
            for key in due.get(stamp, []):
                controller = templates.get(key)
                if controller is None or not controller.first_decision_time <= t < controller.membership_end_time:
                    continue
                if key not in agents:
                    env = Ns3ClusterEnvironment([by_sta[i] for i in controller.controlled_stas],
                                                [by_ap[i] for i in controller.controlled_aps],
                                                session, beta=params['beta'])
                    environments[key] = env
                    agents[key] = _frozen_agent(env, controller.MDP_class, result['qdb'])
                env, agent = environments[key], agents[key]
                state = env._get_state(t)
                action = (int(agent._search(agent._state_tensor(state))[0].item())
                          if agent.architecture == 'AQL' else agent.select_action(state, exploration=False))
                assignments.update(env.assignments(action))
                selected[key] = int(action)
            session.associate(assignments)
            if selected:
                inference_history.append({'time': window['source_start_time'] + t, 'actions': selected})
            if stamp not in measure_stamps:
                continue
            i = measure_stamps[stamp]
            if sr is not None:
                sr.step(t, active_stas, active_aps, None, session)
            counters[i] = session.snapshot['delivered_bytes']
            associations[i] = session.snapshot['actual_ap_ids']
            si = [sta_index[s.sta_id] for s in active_stas]
            ai = [ap_index[a.ap_id] for a in active_aps]
            demand = demands_at(window, [s.sta_id for s in active_stas], t)
            rates[i, si], active_mask[i, si] = demand, True
            ap_loads = np.zeros(len(active_aps))
            if active_stas and active_aps:
                whole = Ns3ClusterEnvironment(active_stas, active_aps, session, beta=params['beta'])
                whole.sync(t)
                capacities[i, si] = whole.get_theoretical_throughputs(t)
                ap_loads = whole.connection_matrix.T @ demand
            loads[i, ai] = ap_loads
            fairness[i], per_cluster = _cluster_fairness([a.ap_id for a in active_aps], ap_loads, partitions[i])
            cluster_fairness.append(per_cluster)
        runtime = session.runtime
    delivered = np.diff(counters, axis=0) * 8 / (dt * 1e6)
    if np.any(delivered < 0):
        raise RuntimeError('Delivered-byte counters moved backwards')
    counts = active_mask.sum(axis=1)
    throughput_means = np.divide(capacities.sum(axis=1), counts, out=np.zeros(count), where=counts > 0)
    delivered_means = np.divide(delivered.sum(axis=1), counts, out=np.zeros(count), where=counts > 0)
    if not np.isfinite(fairness).any():
        raise ValueError('No active cluster exists during the requested evaluation window')
    return {
        'evaluation_start_time': window['source_start_time'], 'evaluation_end_time': window['source_end_time'],
        'evaluation_times': times + window['source_start_time'], 'local_evaluation_times': times,
        'evaluation_sta_ids': tuple(sta_index), 'evaluation_ap_ids': tuple(ap_index),
        'evaluation_active_sta_mask': active_mask, 'evaluation_required_rates_mbps': rates,
        'evaluation_sta_throughputs_mbps': capacities, 'evaluation_mean_throughputs_mbps': throughput_means,
        'window_mean_throughput_mbps': float(throughput_means.mean()),
        'evaluation_jain_indices': fairness, 'mean_jain_index': float(np.nanmean(fairness)),
        'evaluation_ap_demand_loads_mbps': loads, 'cluster_jain_indices': cluster_fairness,
        'actual_association_ap_ids': associations, 'inference_history': inference_history,
        'sr_inference_history': deepcopy(sr.history) if sr is not None else [],
        'packet_delivery': {'evaluation_start_time': window['source_start_time'],
                            'evaluation_end_time': window['source_end_time'],
                            'mean_delivered_throughput_per_sta_mbps': float(delivered_means.mean()),
                            'sta_delivered_throughputs_mbps': delivered,
                            'evaluation_mean_delivered_throughputs_mbps': delivered_means,
                            'total_delivered_bits': float(delivered.sum() * dt * 1e6),
                            'delivery_model': 'ns3_packets'},
        'evaluation_scope': ('final window of original deployment' if result['training_end_time'] == scenario['generated_duration']
                             else 'final window of simulated prefix'),
        'source_scenario_duration': float(scenario['generated_duration']),
        'initial_packet_state': window['initial_packet_state'],
        'initial_cca_dbm': window_params['ns3']['cca_sensitivity_dbm'],
        'sr_participation': deepcopy(participation),
        'sr_policy_source': deepcopy(policy[1]),
        'sr_inference_ap_ids': (tuple(sorted(ap.ap_id for ap in scenario['APs'] if ap_channel(ap, params) == 38))
                                if policy[1] is not None else tuple(participation['eligible_ap_ids'])
                                if participation is not None and use_sr else ()),
        'evaluation_fixed_cca_dbm': window_params['ns3']['cca_sensitivity_dbm'],
        'radio_backend': 'ns3', 'evaluation_backend': 'ns3',
        'training_backend': result['simulation_parameters']['radio_backend'], 'ns3_runtime': runtime,
    }


def evaluate_single_class_tail(result, scenario, params, *, max_rssi=False, **options):
    """Replay the original deployment with SR disabled and one optional frozen RAPSOVA class."""
    policy = dict(result, sr_enabled=False, rapsova_enabled=not max_rssi,
                  configuration_name='Max-RSSI' if max_rssi else f"Frozen threshold {result['threshold']:g}")
    return evaluate_scenario_tail(policy, scenario, dict(params, fixed_cca_dbm=result['fixed_cca_dbm']),
                                  target_classes=[result['target_class']], **options)


def evaluate_multiclass_tail(result, scenario, params, *, duration=10., seed=1042, progress=True, sr_cache_dir=None):
    """Freeze every trained RAPSOVA class and every channel on the retained deployment."""
    from architectures import class_architectures
    classes = tuple(class_architectures(params))
    if set(result['thresholds']['rapsova']) != set(classes):
        raise ValueError('All RAPSOVA classes must be represented in the trained configuration')
    return evaluate_scenario_tail(result, scenario, params, duration=duration, seed=seed,
                                  progress=progress, target_classes=classes, sr_cache_dir=sr_cache_dir)

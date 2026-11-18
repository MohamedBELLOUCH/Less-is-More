"""Network-wide frozen-QDB inference on the saved scenario continuation."""

import copy
from bisect import bisect_right
from contextlib import contextmanager
from numbers import Integral, Real
import random
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from architectures import architecture_classes
from cluster_environment import Cluster_Environment
from response_timing import RESPONSE_TIME_MODEL, regular_grid_times
from utils import basic_association_decision


def network_evaluation_window(scenario, training_steps, duration=10.):
    """Reserve [T, T+duration), starting at the first unprocessed master event.

    Check this before training. Reuse the saved grid and event instants; never
    extrapolate node activity/mobility beyond the generated scenario.
    """
    if isinstance(training_steps, bool) or not isinstance(training_steps, Integral) or training_steps < 1:
        raise ValueError('training_steps must be a positive integer event count')
    if (isinstance(duration, bool) or not isinstance(duration, Real)
            or not np.isfinite(duration) or duration <= 0):
        raise ValueError('Evaluation duration must be positive and finite')
    times = np.asarray(sorted(scenario['decision_times_dict']), dtype=float)
    if len(times) <= training_steps:
        raise ValueError('Not enough scenario decisions after training; lower training_steps or generate a longer scenario')
    start = float(times[training_steps])
    end = start + float(duration)
    covered_end = min(float(times[-1]), float(scenario.get('stopping_time', times[-1])))
    if not np.isfinite(end) or end <= start or end > covered_end:
        raise ValueError('Scenario must cover the entire evaluation window; lower training_steps or generate a longer scenario')
    return start, end, times[(times >= start) & (times < end)]


@contextmanager
def _numpy_stream(rng):
    """Use existing node sampling with a private stream, independent of radio draws."""
    saved = np.random.get_state()
    np.random.set_state(rng.get_state())
    try:
        yield
    finally:
        rng.set_state(np.random.get_state())
        np.random.set_state(saved)


def _cluster_partitions(scenario, times, first_step):
    """Recover the saved AP partition, including clusters without RL agents.

    Generators key AP.cluster_membership_history by the global decision index.
    Read that history instead of reclustering or inferring clusters from each
    policy's associations. This gives both methods exactly the same partition.
    """
    histories = {}
    for ap in scenario['APs']:
        keys = sorted(ap.cluster_membership_history)
        histories[ap.ap_id] = keys, [ap.cluster_membership_history[k] for k in keys]
    master_times = sorted(scenario.get('decision_times_dict', {}))
    partitions = []
    for offset, t in enumerate(times):
        # Measurement instants may omit physical events and class responses.
        # Membership histories are indexed by the complete master timeline.
        step = bisect_right(master_times, t) - 1 if master_times else first_step + offset
        groups = {}
        for ap in scenario['APs']:
            if not ap.is_active(t):
                continue
            keys, memberships = histories[ap.ap_id]
            index = bisect_right(keys, step) - 1
            if index < 0:
                raise ValueError(f'Missing saved cluster membership for active AP {ap.ap_id} at t={t}')
            groups.setdefault(memberships[index], []).append(ap.ap_id)
        partitions.append(tuple(tuple(ids) for ids in groups.values()))
    return partitions


def _cluster_fairness(ap_ids, loads, ap_clusters):
    """Jain per cluster, then an unweighted mean across the current clusters."""
    flat = [identifier for group in ap_clusters for identifier in group]
    if (len(flat) != len(set(flat)) or set(flat) != set(ap_ids)
            or any(not group for group in ap_clusters)):
        raise ValueError('AP clusters must partition all active APs exactly once')
    by_id = dict(zip(ap_ids, loads))
    indices = {}
    for group in ap_clusters:
        demands = np.asarray([by_id[identifier] for identifier in group])
        indices[tuple(group)] = (float(demands.sum()**2 / (len(group) * np.square(demands).sum()))
                                 if np.any(demands) else 1.)
    return (float(np.mean(list(indices.values()))) if indices else float('nan')), indices


def _network_metrics(stas, aps, required_rates, t, *, ap_clusters):
    """Network throughput, and AP-demand fairness computed within clusters first."""
    association = np.zeros((len(stas), len(aps)), dtype=int)
    indices = {ap.ap_id: j for j, ap in enumerate(aps)}
    for i, sta in enumerate(stas):
        if sta.connected_ap is not None and sta.connected_ap.ap_id in indices:
            association[i, indices[sta.connected_ap.ap_id]] = 1
    throughputs = np.zeros(len(stas))
    if stas and aps:
        env = Cluster_Environment(stas, aps)
        env.connection_matrix = association
        throughputs = env.get_theoretical_throughputs(t)
    loads = association.T @ required_rates
    fairness, cluster_indices = _cluster_fairness(tuple(indices), loads, ap_clusters)
    return throughputs, loads, fairness, cluster_indices


def _frozen_agent(env, pair, qdb):
    """Load only committed QDB parameters, including AQL's critic and proposal."""
    _, agent_class, _ = architecture_classes(qdb.architectures[pair])
    agent = agent_class(env, qdb.request_model(pair)[0][0], epsilon_start=0., device='cpu')
    for network in (agent.policy_net, agent.target_net):
        network.eval()
        network.requires_grad_(False)
    return agent


def evaluate_network_policies(scenario, qdb, *, initial_nodes, duration=10., seed=42, progress=True):
    """Compare frozen QDB policies with network-wide max-RSSI after training.

    initial_nodes is the (STAs, APs) returned by true training. Each method uses
    its own copy of this same association state and the saved continuation.
    RAPSOVA uses scenario cluster schedules and loads fresh agents solely from
    the final QDB; local subcontroller weights are never used. Free-STA fallback
    assignments follow the original RAPSOVA schedule. Max-RSSI sees all active APs.

    For scenarios with class response times, physical events and class responses
    are processed on the saved master timeline. Max-RSSI acts, and both methods
    are measured, on the global time_step grid. Associations are held between
    each method's own responses; an inactive STA/AP is disconnected immediately.
    Older saved scenarios retain their original common decision timeline.

    The metric at each measurement averages load-shared Shannon rates across ALL
    active STAs, not cluster means. Fairness first computes Jain's index across
    the AP demand totals WITHIN each saved cluster, including zero-load APs, then
    averages equally across clusters at that instant. Both sampled metrics
    are averaged equally over the window. Empty-STA instants have throughput
    zero. A zero-demand cluster has Jain 1, as does a one-AP cluster. With no
    active clusters, fairness is NaN and excluded from its window mean (NaN if
    none). No reward/training is called.
    """
    if getattr(qdb, 'approximate_rewards', True):
        raise ValueError('Evaluation requires a QDB returned by true training')
    start, end, times = network_evaluation_window(scenario, qdb.training_steps, duration)
    training_end = sorted(scenario['decision_times_dict'])[qdb.training_steps - 1]
    if qdb.training_end_time != training_end:
        raise ValueError('QDB training cutoff does not match this scenario')
    if ({s.sta_id for s in initial_nodes[0]} != {s.sta_id for s in scenario['STAs']}
            or {a.ap_id for a in initial_nodes[1]} != {a.ap_id for a in scenario['APs']}):
        raise ValueError('initial_nodes must contain the training scenario nodes')
    class_timing = scenario.get('response_time_model') == RESPONSE_TIME_MODEL
    measurement_times = (np.asarray(regular_grid_times(
        start, end, scenario['simulation_params']['time_step']), dtype=float)
        if class_timing else times)
    if not len(measurement_times):
        raise ValueError('Evaluation window must contain at least one time_step grid measurement')
    # Generated scenarios already contain this grid; the union also makes the
    # measurement contract explicit for manually constructed saved scenarios.
    event_times = np.union1d(times, measurement_times)
    measurement_indices = {t: i for i, t in enumerate(measurement_times)}
    partitions = _cluster_partitions(scenario, measurement_times, qdb.training_steps)
    # Isolate all inference randomness from the caller and preserve the source QDB.
    numpy_state, python_state = np.random.get_state(), random.getstate()
    results = {}
    try:
        with torch.random.fork_rng(devices=[]):
            for method in ('RAPSOVA', 'Max-RSSI'):
                random.seed(seed)
                torch.default_generator.manual_seed(seed)
                np.random.seed(seed + 1)
                demand_rng = np.random.RandomState(seed + 2)
                stas, aps = copy.deepcopy(initial_nodes)
                sta_by_id, ap_by_id = ({s.sta_id: s for s in stas}, {a.ap_id: a for a in aps})
                frozen_agents, environments = {}, {}
                history, inference_history = [], []
                started = time.perf_counter()
                with torch.no_grad(), tqdm(event_times, desc=f'{method} frozen network inference',
                                          unit='event', disable=not progress,
                                          dynamic_ncols=True) as instants:
                    for t in instants:
                        active_stas = [s for s in stas if s.is_active(t)]
                        active_aps = [a for a in aps if a.is_active(t)]
                        for sta in stas:
                            if sta.connected_ap is not None and (
                                    not sta.is_active(t) or not sta.connected_ap.is_active(t)):
                                sta.assign_to_ap(None, t)
                        with _numpy_stream(demand_rng):
                            rates = np.asarray([s.get_data_rate(t) for s in active_stas], dtype=float)
                        demand = dict(zip((s.sta_id for s in active_stas), rates))
                        actions = {}
                        is_measurement = t in measurement_indices
                        if method == 'Max-RSSI':
                            if is_measurement:
                                basic_association_decision(active_stas, active_aps, t)
                                inference_history.append({'time': float(t), 'cluster_actions': {}})
                        else:
                            for sta_id, ap_id in scenario['Free_STAs'].get(t, []):
                                sta_by_id[sta_id].assign_to_ap(None if ap_id is None else ap_by_id[ap_id], t)
                            identifiers = dict.fromkeys(c for c in scenario['decision_times_dict'].get(t, [])
                                                        if len(c) == 3)
                            for identifier in identifiers:
                                # Only schedule/membership metadata are read from the local templates.
                                template = scenario['subcontrollers_agents'][identifier]
                                if identifier not in environments:
                                    environments[identifier] = Cluster_Environment(
                                        [sta_by_id[i] for i in template.controlled_stas],
                                        [ap_by_id[i] for i in template.controlled_aps])
                                env = environments[identifier]
                                pair = env.num_stas, env.num_aps
                                if pair not in frozen_agents:
                                    frozen_agents[pair] = _frozen_agent(env, pair, qdb)
                                agent = frozen_agents[pair]
                                agent.env = env
                                state = env._get_state(t, required_rates=[demand[s.sta_id] for s in env.stas])
                                if agent.architecture == 'AQL':
                                    # Reuse sampled maximization without select_action's replay-label cache.
                                    action = int(agent._search(agent._state_tensor(state))[0].item())
                                else:
                                    action = agent.select_action(state, exploration=False)
                                env.set_action(action, t)
                                actions[identifier] = action
                            if actions:
                                inference_history.append({'time': float(t), 'cluster_actions': actions.copy()})
                        if not is_measurement:
                            continue
                        evaluation_step = measurement_indices[t]
                        throughputs, loads, fairness, cluster_indices = _network_metrics(
                            active_stas, active_aps, rates, t, ap_clusters=partitions[evaluation_step])
                        history.append({
                            'sta_ids': tuple(s.sta_id for s in active_stas),
                            'ap_ids': tuple(a.ap_id for a in active_aps),
                            'required_rates_mbps': rates,
                            'associations': tuple(None if s.connected_ap is None else s.connected_ap.ap_id
                                                  for s in active_stas),
                            'sta_throughputs_mbps': throughputs,
                            'ap_demands_mbps': loads,
                            'mean_throughput_mbps': float(throughputs.mean()) if len(throughputs) else 0.,
                            'jain_index': fairness, 'cluster_jain_indices': cluster_indices,
                            'cluster_actions': actions,
                        })
                mean_rates = np.asarray([h['mean_throughput_mbps'] for h in history])
                fairness = np.asarray([h['jain_index'] for h in history])
                defined = np.isfinite(fairness)
                results[method] = {
                    'evaluation_start_time': start, 'evaluation_end_time': end,
                    'evaluation_times': measurement_times.copy(), 'history': history,
                    'measurement_time_step': (scenario['simulation_params']['time_step']
                                              if class_timing else None),
                    'inference_times': np.asarray([row['time'] for row in inference_history]),
                    'inference_history': inference_history,
                    'evaluation_mean_throughputs_mbps': mean_rates,
                    'evaluation_jain_indices': fairness,
                    'window_mean_throughput_mbps': float(mean_rates.mean()),
                    'mean_jain_index': float(fairness[defined].mean()) if defined.any() else float('nan'),
                    'fairness_valid_steps': int(defined.sum()),
                    'evaluation_seconds': time.perf_counter() - started,
                    'frozen_agents': frozen_agents,
                    'qdb_training_interactions': {pair: int(qdb.QDB[pair][1]) for pair in frozen_agents},
                }
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    return results

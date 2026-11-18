"""Experiment 1 packet-level training and frozen-QDB evaluation."""
from bisect import bisect_right
from copy import deepcopy
from numbers import Real
import numpy as np
import torch
from tqdm.auto import tqdm

from architectures import architecture_classes, class_architectures, convert_subcontroller
from qdb import QDBMS
from simulation import decision_times
from response_timing import is_grid_time, regular_grid_times
from network_evaluation import _frozen_agent
from .client import Session, check_runtime
from .scenario import prepare_scenario, environment_scenario, demands_at, ns_time
from .environment import Ns3ClusterEnvironment, sync_node_graph
from experiment_analysis.transfer_learning import _seeded
from collections import defaultdict
from threshold_sequences import ThresholdSchedule
from scenario_duration import simulation_prefix, training_duration_metadata


def _best_ap(session, sta_id, ap_ids):
    if not ap_ids:
        return None
    links = session.snapshot['links']
    s, count = session.sta_index[sta_id], len(session.sta_ids)
    return max(ap_ids, key=lambda a: links[session.ap_index[a]*count+s]['rx_dbm'])


def _fallback(scenario, templates, session, t, master_times):
    protected = set()
    for controller in templates.values():
        end = getattr(controller, 'membership_end_time', controller.upload_instant)
        if controller.first_decision_time <= t < end:
            protected.update(controller.controlled_stas)
    active_aps = [ap for ap in scenario['APs'] if ap.is_active(t)]
    groups, clusters = {}, {}
    event_index = bisect_right(master_times, t)-1
    for ap in active_aps:
        keys = sorted(ap.cluster_membership_history)
        j = bisect_right(keys, event_index)-1
        if j < 0:
            raise ValueError('Missing AP partition history')
        cluster = ap.cluster_membership_history[keys[j]]
        groups.setdefault(cluster, []).append(ap.ap_id)
        clusters[ap.ap_id] = cluster
    assignments = {}
    for sta in scenario['STAs']:
        if not sta.is_active(t):
            assignments[sta.sta_id] = None
        elif sta.sta_id not in protected:
            if active_aps:
                nearest = min(active_aps, key=lambda ap: np.linalg.norm(ap.position-sta.get_position(t)))
                choices = groups[clusters[nearest.ap_id]]
            else:
                choices = []
            assignments[sta.sta_id] = _best_ap(session, sta.sta_id, choices)
    return assignments


def simulate_single_mdp_class(scenario, target_class=(5, 3), *, threshold=0.,
                              omega=0., horizon=-1, fixed_cca_dbm=-82., seed=42,
                              progress=True, radio_controller=None, simulation_duration=None):
    scenario = simulation_prefix(scenario, simulation_duration)
    with _seeded(seed):
        return _simulate_single_mdp_class(scenario, target_class, threshold=threshold,
            omega=omega, horizon=horizon, fixed_cca_dbm=fixed_cca_dbm, seed=seed, progress=progress,
            radio_controller=radio_controller)


def simulate_mdp_classes(scenario, thresholds, *, horizon=-1, seed=42,
                         progress=True, radio_controller=None, fixed_cca_dbm=-82.,
                         threshold_sequences=None, simulation_duration=None):
    """Train all load-balancing classes together in a single live packet session."""
    scenario = simulation_prefix(scenario, simulation_duration)
    classes = class_architectures(scenario['simulation_params'])
    if set(thresholds) != set(classes) or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not np.isfinite(v)
            for v in thresholds.values()):
        raise ValueError('Provide one finite threshold for every RAPSOVA class')
    schedule = (None if threshold_sequences is None else
                ThresholdSchedule(scenario, threshold_sequences, thresholds))
    with _seeded(seed):
        return _simulate_single_mdp_class(scenario, None, threshold=0., omega=0.,
            horizon=horizon, fixed_cca_dbm=fixed_cca_dbm, seed=seed, progress=progress,
            radio_controller=radio_controller, class_thresholds=thresholds, class_schedule=schedule)


def _simulate_single_mdp_class(scenario, target_class, *, threshold, omega, horizon,
                               fixed_cca_dbm, seed, progress, radio_controller=None,
                               class_thresholds=None, class_schedule=None):
    check_runtime(scenario['simulation_params'])
    if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
            or not np.isfinite(threshold) or isinstance(fixed_cca_dbm, bool)
            or not np.isfinite(fixed_cca_dbm) or not -110 <= fixed_cca_dbm <= -10):
        raise ValueError('Finite upload threshold and CCA sensitivity between -110 and -10 dBm required')
    # Saved exogenous demands do not change when the learner/packet seed changes.
    demand_seed = scenario.get('experiment_seed',
        scenario.get('ns3_demand_history', {}).get('identity', (None, seed))[1])
    scenario = prepare_scenario(scenario, demand_seed)
    params = scenario['simulation_params']
    pair = tuple(target_class) if target_class is not None else None
    selected = class_architectures(params)
    if pair is not None and pair not in selected:
        raise ValueError('Target class exceeds controller capacity')
    times = decision_times(scenario, horizon)
    if not times:
        raise ValueError('At least one control event is required')
    master = sorted(scenario['decision_times_dict'])
    stas, aps = deepcopy((scenario['STAs'], scenario['APs']))
    by_sta, by_ap = {s.sta_id:s for s in stas}, {a.ap_id:a for a in aps}
    templates = {}
    for key, value in scenario['subcontrollers_agents'].items():
        if pair is None or value.MDP_class == pair:
            templates[key] = convert_subcontroller(deepcopy(value), selected[value.MDP_class])
            templates[key].membership_end_time = getattr(value, 'membership_end_time', value.upload_instant)
    database = QDBMS(*params['controller_capacity'], architecture=params.get('architecture','RAPSOVA'),
                     zeta_small=params['zeta_small'], zeta_high=params['zeta_high'])
    database.quality_history = {p:[{'time':float(times[0]), 'Q_QDB':0.}]
                                for p in (selected if pair is None else [pair])}
    pending, action_times, reward_times, agents = {}, {}, {}, {}
    overhead = 0
    with Session(scenario, seed) as session:
        iterations = (progress(times) if callable(progress) else
                      tqdm(times, desc='RAPSOVA ns-3 training', unit='event', disable=not progress))
        for t in iterations:
            session.advance(t)
            sync_node_graph(stas, aps, session)
            if radio_controller is not None:
                radio_controller.before_event(t, stas, aps, session)
            due = list(dict.fromkeys(key for key in scenario['decision_times_dict'][t] if key in templates))
            # Complete the preceding transition BEFORE issuing this boundary's actions.
            for key in due:
                if key not in agents:
                    controller = templates[key]
                    update = database.request_model(controller.MDP_class)
                    env = Ns3ClusterEnvironment([by_sta[i] for i in controller.controlled_stas],
                          [by_ap[i] for i in controller.controlled_aps], session, beta=params['beta'])
                    controller.local_environment = env
                    controller.scheduled_decisions = controller.n_interactions
                    controller.n_interactions = max(0, controller.scheduled_decisions - 1)
                    controller.n_episodes = controller.n_interactions // controller.episode_length
                    controller.agent = controller.agent_class(
                        env, update[0][0], update[0][1], device=params.get('training_device', 'cpu'))
                    controller.associated_values = [update[1], update[2]]
                    agents[key] = controller
                    action_times[key], reward_times[key] = [], []
                controller = agents[key]
                env = controller.local_environment
                if key in pending:
                    state, action = pending.pop(key)
                    reward = env._get_reward(t)
                    next_state = env._get_state(t)
                    controller.agent.replay_buffer.push(state, action, reward, next_state, False)
                    controller.agent.train_step()
                    controller.rewards_history.append(reward)
                    controller.current_episode_rewards.append(reward)
                    reward_times[key].append(float(t))
                    if len(controller.current_episode_rewards) == controller.episode_length:
                        controller.cumulative_rewards_history.append(float(sum(controller.current_episode_rewards)))
                        controller.current_episode_rewards = []
            # Every candidate uses the same pre-batch quality; retain the existing strict gate.
            uploading = defaultdict(list)
            for key in due:
                if templates[key].upload_instant == t:
                    uploading[templates[key].MDP_class].append(key)
            for upload_pair, candidates in uploading.items():
                upload_threshold = (class_schedule.next_threshold(upload_pair) if class_schedule is not None
                                    else threshold if class_thresholds is None else class_thresholds[upload_pair])
                before = database.request_value_strategy2(upload_pair)
                updates = []
                for key in candidates:
                    c = agents[key]
                    c.upload_local_quality = c.compute_associated_value_strategy_2(omega)
                    c.upload_qdb_quality_before = before
                    c.upload_gate_passed = c.upload_condition_strategy_2(before, upload_threshold, omega)
                    c.upload_threshold = float(upload_threshold)
                    if c.upload_gate_passed:
                        updates.append(c.get_local_update(omega))
                        overhead += 1
                for update in updates:
                    database.upload_strategy_2(upload_pair, update)
                after = database.request_value_strategy2(upload_pair)
                database.quality_history[upload_pair].append({'time':float(t),'Q_QDB':after})
                for key in candidates:
                    agents[key].upload_qdb_quality_after = after
            assignments = _fallback(scenario, templates, session, t, master) if is_grid_time(t, params['time_step']) else {}
            # All due learners use one pre-action snapshot. No ns-3 time advances here.
            for key in due:
                c = agents[key]
                state = c.local_environment._get_state(t)
                action = c.agent.select_action(state)
                assignments.update(c.local_environment.assignments(action))
                action_times[key].append(float(t))
                if t < c.upload_instant:
                    pending[key] = (state, action)
            session.associate(assignments)
            if radio_controller is not None:
                radio_controller.after_event(t, stas, aps, session)
        packet_statistics = deepcopy(session.snapshot)
        runtime = deepcopy(session.runtime)
        # Do not invent a completed reward for a transition cut off before its response.
        for c in agents.values():
            c.local_environment.session = None
    history = []
    for key, c in sorted(agents.items(), key=lambda item:(item[1].first_decision_time,item[0])):
        rewards = np.asarray(c.rewards_history, float)
        instants = np.asarray(reward_times[key], float)
        completed = np.asarray(c.cumulative_rewards_history, float)
        episode_ends = (np.arange(1,len(completed)+1)*c.episode_length-1).astype(int)
        history.append({
            'visit':len(history)+1,'identifier':key,'MDP_class':c.MDP_class,'architecture':c.architecture,
            'STA_ids':tuple(c.controlled_stas),'AP_ids':tuple(c.controlled_aps),
            'start_time':c.first_decision_time,'membership_end_time':getattr(c,'membership_end_time',c.upload_instant),
            'last_decision_time':action_times[key][-1], 'scheduled_upload_time':c.upload_instant,
            'scheduled_upload_reached':hasattr(c,'upload_gate_passed'),
            'Q_local':getattr(c,'upload_local_quality',c.compute_associated_value_strategy_2(omega)),
            'Q_QDB_before_upload':getattr(c,'upload_qdb_quality_before',None),
            'Q_QDB_after_upload':getattr(c,'upload_qdb_quality_after',None),
            'upload_gate_passed':getattr(c,'upload_gate_passed',None),
            'upload_threshold':getattr(c,'upload_threshold',None),
            'decision_times':instants,'association_decision_times':np.asarray(action_times[key]),
            'rewards':rewards,'running_cumulative_rewards':np.cumsum(rewards),
            'cumulative_rewards':completed,'episode_end_times':instants[episode_ends],
            'partial_episode_rewards':np.asarray(c.current_episode_rewards),
            'pending_transition_at_cutoff':key in pending,
            'final_action_unmeasured':bool(action_times[key]),
            'total_reward':float(rewards.sum()),'interactions':len(rewards),'optimizer_updates':c.agent.step_count})
    database.training_steps, database.training_end_time = len(times), float(times[-1])
    database.approximate_rewards = False
    database.radio_backend, database.reward_mode = 'ns3', params['ns3']['reward_mode']
    return {**training_duration_metadata(scenario), 'target_class':pair,'threshold':float(threshold),'fixed_cca_dbm':fixed_cca_dbm,
            'history':history,'subcontrollers':agents,'qdb':database,'STAs':stas,'APs':aps,
            'uploads':overhead,'training_steps':len(times),'training_end_time':float(times[-1]),
            'fixed_cca_statistics':{'packet_statistics':packet_statistics},
            'qdb_quality_history':database.quality_history if pair is None else database.quality_history[pair],
            'radio_backend':'ns3','reward_mode':params['ns3']['reward_mode'],'ns3_runtime':runtime}


def evaluate_policy(environment, params, *, qdb=None, seed=1042, duration=10., progress=True,
                    name='Max-RSSI', sr_policy=None):
    """Evaluate a frozen Python- or ns-3-trained policy on the packet network.

    Both environments share state units/order and action encoding. Changing the
    radio model can change policy performance; no adaptation or training occurs.
    """
    with _seeded(seed):
        return _evaluate_policy(environment, params, qdb=qdb, seed=seed,
                                duration=duration, progress=progress, name=name, sr_policy=sr_policy)


def _evaluate_policy(environment, params, *, qdb, seed, duration, progress, name, sr_policy=None):
    if qdb is not None and getattr(qdb, 'approximate_rewards', True):
        raise ValueError('ns-3 evaluation requires a QDB from true training')
    # Legacy analytical QDBs predate this attribute. Keep their provenance
    # distinct from the backend supplying observations and measurements here.
    training_backend = None if qdb is None else getattr(qdb, 'radio_backend', 'python')
    check_runtime(params)
    if not np.isfinite(duration) or duration <= 0 or duration > environment.scenario_duration:
        raise ValueError('Evaluation must fit the generated trajectory')
    scenario = environment_scenario(environment, params, seed)
    dt = environment.time_step
    times = np.asarray(regular_grid_times(0.,duration,dt))
    if not np.isclose(len(times)*dt,duration):
        raise ValueError('Evaluation requires complete measurement intervals')
    responses = regular_grid_times(0.,duration, dt if qdb is None else environment.response_time)
    clocks = sorted({ns_time(t) for t in [*times,*responses,duration]})
    measures = {ns_time(t):i for i,t in enumerate(times)}
    decisions = set(map(ns_time,responses))
    if sr_policy is not None and not np.isclose(params.get('sr_time_step', dt), dt):
        raise ValueError('Joint packet evaluation requires SR slots on the measurement grid')
    n, m = environment.num_stas, environment.num_aps
    rates, capacities, fairness, actions, loads = [], [], [], [], []
    provenance, actual_history, rewards = [], [], []
    counters = [None]*(len(times)+1)
    with Session(scenario,seed) as session:
        stas, aps = deepcopy((environment.stas,environment.aps))
        env = Ns3ClusterEnvironment(stas,aps,session,beta=params['beta'])
        agent = None if qdb is None else _frozen_agent(env,(n,m),qdb)
        action = 0
        for stamp in tqdm(clocks,desc=f'{name}: ns-3 frozen evaluation',disable=not progress,unit='event'):
            t = stamp/1e9
            session.advance(t)
            if stamp in decisions:
                if agent is None:
                    matrix = env.get_max_rssi_association_matrix(t)
                    action = int(sum(int(a)*m**i for i,a in enumerate(matrix.argmax(axis=1))))
                else:
                    with torch.no_grad():
                        state = env._get_state(t)
                        action = (int(agent._search(agent._state_tensor(state))[0].item())
                                  if agent.architecture=='AQL' else agent.select_action(state,exploration=False))
                env.set_action(action,t)
            if sr_policy is not None and stamp in measures:
                sr_policy.step(t, session)
            if stamp in measures:
                i = measures[stamp]
                env.sync(t)
                demand = demands_at(scenario,[s.sta_id for s in stas],t)
                ap_demands = env.connection_matrix.T @ demand
                fairness.append(float(ap_demands.sum()**2/(m*np.square(ap_demands).sum())) if np.any(ap_demands) else 1.)
                capacities.append(env.get_theoretical_throughputs(t))
                rates.append(demand);loads.append(ap_demands);actions.append(action)
                actual_history.append(session.snapshot['actual_ap_ids'].copy())
                rewards.append(env._get_reward(t))
                provenance.append([link['measured'] for link in session.snapshot['links']])
                counters[i] = np.array(session.snapshot['delivered_bytes'],float)
        counters[-1] = np.array(session.snapshot['delivered_bytes'],float)
        offered = np.array(session.snapshot['offered_bytes'],float)
        packet_snapshot = deepcopy(session.snapshot)
        runtime = session.runtime
    delivered = np.diff(np.stack(counters),axis=0)*8/(dt*1e6)
    delivery = {'evaluation_times':times,'evaluation_start_time':0.,'evaluation_end_time':duration,
        'sta_delivered_throughputs_mbps':delivered,'mean_delivered_throughput_per_sta_mbps':float(delivered.mean()),
        'window_sta_delivered_throughputs_mbps':delivered.mean(axis=0),
        'total_delivered_bits':float((counters[-1]-counters[0]).sum()*8),
        'total_offered_bits':float(offered.sum()*8),
        'application_queue_bits':np.array(packet_snapshot['application_queue_bytes'])*8,
        'packet_statistics':packet_snapshot,'radio_backend':'ns3',
        'training_backend':training_backend,'evaluation_backend':'ns3'}
    return {'evaluation_times':times,'evaluation_start_time':0.,'evaluation_end_time':duration,
        'evaluation_actions':np.array(actions),'evaluation_required_rates_mbps':np.stack(rates),
        'evaluation_rewards':np.array(rewards),'evaluation_sta_throughputs_mbps':np.stack(capacities),
        'evaluation_mean_throughputs_mbps':np.mean(capacities,axis=1),
        'window_mean_throughput_mbps':float(np.mean(capacities)),
        'window_sta_throughputs_mbps':np.mean(capacities,axis=0),
        'mean_jain_index':float(np.mean(fairness)),'evaluation_jain_indices':np.array(fairness),
        'evaluation_ap_demand_loads_mbps':np.stack(loads),'actual_association_ap_ids':np.asarray(actual_history),
        'packet_measurement_mask':np.asarray(provenance),'packet_delivery':delivery,
        'radio_backend':'ns3','training_backend':training_backend,'evaluation_backend':'ns3',
        'ns3_runtime':runtime,'metric_input':'ns3_SINR_with_marked_candidate_estimates',
        'sr_inference_history':deepcopy(sr_policy.history) if sr_policy is not None else []}

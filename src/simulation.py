"""Common event loop for the retained RAPSOVA simulation strategies."""

import copy
import random
from collections import defaultdict
from numbers import Integral

import numpy as np
from tqdm.auto import tqdm

from qdb import QDBMS
from architectures import convert_subcontroller, class_architectures
from threshold_sequences import ThresholdSchedule
from utils import basic_association_decision
from response_timing import RESPONSE_TIME_MODEL, is_grid_time
from cluster_environment import _validate_beta
from python_radio import configure_python_radio
from scenario_duration import simulation_prefix


def decision_times(scenario, horizon=-1, *, simulation_duration=None):
    """Select master event instants; -1 or None means the full scenario.

    A nonnegative horizon limits the number of instants, not simulated seconds
    or updates per controller. Physical events and class response instants share
    this timeline; only controllers whose response is due interact at an event.
    """
    times = sorted(simulation_prefix(scenario, simulation_duration)["decision_times_dict"])
    if horizon is None or horizon == -1:
        return times
    if not isinstance(horizon, Integral) or horizon < 0:
        raise ValueError("horizon must be -1, None, or a nonnegative integer")
    return times[:horizon]


def reward_metrics(agents):
    """Return the shared learning performance and legacy reward diagnostics.

    Only visits reaching their scheduled trigger contribute to performance.
    """
    best, worst = {}, {}
    for agent in agents.values():
        rewards = agent.cumulative_rewards_history
        if rewards:
            pair = agent.MDP_class
            best[pair] = max(best.get(pair, -np.inf), max(rewards))
            worst[pair] = min(worst.get(pair, np.inf), min(rewards))
    normalized = {}
    for identifier, agent in agents.items():
        if agent.cumulative_rewards_history:
            rewards = np.asarray(agent.cumulative_rewards_history)
            lo, hi = worst[agent.MDP_class], best[agent.MDP_class]
            normalized[identifier] = (
                (rewards - lo) / (hi - lo) if hi > lo else np.zeros(len(rewards))
            )
    from types import SimpleNamespace
    from experiment_analysis.paper_metrics import class_paper_metrics
    from experiment_analysis.learning_performance import combine_learning_performance
    history = [{
        'MDP_class': tuple(agent.MDP_class), 'AP_ids': tuple(agent.controlled_aps),
        'scheduled_upload_reached': True, 'scheduled_upload_time': float(agent.upload_instant),
        'upload_gate_passed': bool(agent.upload_gate_passed),
        'cumulative_rewards': np.asarray(agent.cumulative_rewards_history, dtype=float),
    } for agent in agents.values() if getattr(agent, 'metric_trigger_reached', False)]
    classes = {row['MDP_class'] for row in history}
    qdb = SimpleNamespace(QDB={pair: [[{}, 0.]] for pair in classes})
    result = {'qdb': qdb, 'history': history,
              'training_end_time': max((row['scheduled_upload_time'] for row in history), default=0.)}
    performance = combine_learning_performance(class_paper_metrics(result, pair) for pair in classes)['learning_performance']
    return performance, normalized, best, worst


def simulate_collaboration(scenario, *, threshold_sequences=None, omega=0, horizon=-1,
                           approximate=False, Xi=None, raw=False, max_thresholds=None,
                           architecture=None, return_qdb=False, event_callback=None,
                           progress=True, before_event_callback=None, record_quality_history=False,
                           simulation_duration=None, threshold_callback=None, upload_callback=None):
    """Run Strategy 2 or unconditional raw collaboration on a scenario copy.

    progress may be a bool or a callable wrapping the event times in an iterator
    (for example a notebook's configuration-specific tqdm bar).

    Approximate mode simulates episode rewards, without training or executing
    learned association policies. True mode trains the selected DQA, DQN, or AQL agent.
    simulation_params['beta'] configures reward smoothing (default 0.1) in each
    local environment before its first interaction; the reward formula is unchanged.
    RAPSOVA selects DQN/DQA/AQL per class using m**n and the simulation parameters
    zeta_small/zeta_high. architecture overrides simulation_params['architecture'];
    concrete names force one architecture for comparison, while 'RAPSOVA' enables
    the per-class rule. Missing settings use RAPSOVA with thresholds 32 and 243.
    Each run gets a fresh database with a matching model for every class.
    Overhead counts uploads, as in the existing simulators.
    Strategy 2 consumes one threshold per class triggering instant, with all
    simultaneous candidates in that class sharing the same threshold. Once the
    sequence ends, use that class's separately specified maximum (default 20).
    return_qdb appends the final database to the usual eight diagnostics. Only
    scheduled, accepted uploads enter this database; truncation does not flush
    unfinished local training into it. It records the processed step count/time.
    event_callback(t, stas, aps) runs after association decisions/uploads at each
    master instant, allowing an independent SR clock to share the same live nodes.
    before_event_callback(t, stas, aps) optionally applies experiment-specific
    associations after physical disconnections and before learned decisions.
    record_quality_history records the QDB quality after each upload batch and
    each candidate's local/pre-upload global qualities without changing the gate.
    """
    scenario = simulation_prefix(scenario, simulation_duration)
    if approximate and Xi is None:
        raise ValueError("Xi is required for approximate reward simulations")
    schedule = None if raw else ThresholdSchedule(scenario, threshold_sequences, max_thresholds)
    params = scenario['simulation_params']
    reward_beta = _validate_beta(params.get('beta', .1))
    selected_architectures = class_architectures(params, architecture)
    times = decision_times(scenario, horizon)
    # Copy together so STA/AP references remain within the same object graph.
    stas, aps, agents = copy.deepcopy((
        scenario["STAs"], scenario["APs"], scenario["subcontrollers_agents"]
    ))
    configure_python_radio(aps, params)
    agents = {key: convert_subcontroller(agent, selected_architectures[agent.MDP_class])
              for key, agent in agents.items()}
    sta_by_id = {sta.sta_id: sta for sta in stas}
    ap_by_id = {ap.ap_id: ap for ap in aps}
    capacity = scenario["simulation_params"]["controller_capacity"]
    database = QDBMS(
        *capacity, architecture=params.get('architecture', 'RAPSOVA') if architecture is None else architecture,
        zeta_small=params.get('zeta_small', 2**5), zeta_high=params.get('zeta_high', 3**5),
    )
    if record_quality_history:
        database.quality_history = {
            pair: [{'time': float(times[0]) if times else 0.,
                    'Q_QDB': float(database.request_value_strategy2(pair))}]
            for pair in selected_architectures
        }
    transitions = {}
    for h, clusters in scenario["Clusters"].items():
        transitions[h] = {}
        for i, intervals in clusters.items():
            transitions[h][i] = {
                "all_transitions": len(intervals),
                "manageable_transitions": sum(
                    2 <= len(sta_ids) <= capacity[0]
                    and 2 <= len(ap_ids) <= capacity[1]
                    for sta_ids, ap_ids in intervals.values()
                ),
                "tracked_manageable_transitions": 0,
                "uploads": 0,
            }

    basic_association_decision(
        [sta for sta in stas if sta.is_active(0)],
        [ap for ap in aps if ap.is_active(0)], 0,
    )
    overhead = 0
    # A notebook can supply its own labelled tqdm iterator for this configuration.
    iterations = (progress(times) if callable(progress) else
                  tqdm(times, desc='RAPSOVA training', disable=not progress))
    for t in iterations:
        for sta in stas:
            if sta.connected_ap is not None and (
                not sta.is_active(t) or not sta.connected_ap.is_active(t)
            ):
                sta.assign_to_ap(None, t)
        if before_event_callback is not None:
            before_event_callback(t, stas, aps)
        for sta_id, ap_id in scenario["Free_STAs"].get(t, []):
            ap = None if ap_id is None else ap_by_id[ap_id]
            sta_by_id[sta_id].assign_to_ap(ap, t)
        controllers = list(dict.fromkeys(
            c for c in scenario["decision_times_dict"][t] if len(c) == 3
        ))
        random.shuffle(controllers)
        for c in controllers:
            agent = agents[c]
            if agent.first_decision_time == t:
                update = database.request_model(agent.MDP_class)
                if approximate:
                    agent.initialize_approx(update, sta_by_id, ap_by_id, Xi)
                else:
                    agent.initialize(update, sta_by_id, ap_by_id,
                                     device=params.get('training_device', 'cpu'))
                # Configure the existing reward formula before the first action.
                agent.local_environment.beta = reward_beta
                if params.get('reward_mode') == 'shannon_demand_load_v1':
                    agent.local_environment.reward_mode = params['reward_mode']
            if approximate:
                agent.interact_approx(t)
            else:
                agent.interact(t)

        uploading = defaultdict(list)
        for c in controllers:
            if agents[c].upload_instant == t:
                uploading[agents[c].MDP_class].append(c)
        for pair, candidates in uploading.items():
            threshold = None if raw else schedule.next_threshold(pair)
            if threshold_callback is not None:
                from experiment_analysis.learning_performance import MetricRewardBatch
                rewards = MetricRewardBatch(
                    [np.asarray(agents[c].cumulative_rewards_history, float) for c in candidates],
                    [tuple(agents[c].controlled_aps) for c in candidates])
                selected = float(threshold_callback(pair, t, rewards, database.QDB[pair][0][0]))
                if not raw:
                    threshold = selected
            # All candidates in a class compare to the same pre-commit value.
            global_quality = database.request_value_strategy2(pair)
            updates = []
            for c in candidates:
                agent = agents[c]
                if not raw:
                    agent.upload_threshold = threshold
                    agent.upload_threshold_event = schedule.event_counts[pair]
                counts = transitions[c[0]][c[1]]
                counts["tracked_manageable_transitions"] += 1
                if record_quality_history:
                    agent.upload_local_quality = float(agent.compute_associated_value_strategy_2(omega))
                    agent.upload_qdb_quality_before = float(global_quality)
                gate_passed = raw or agent.upload_condition_strategy_2(
                    global_quality, threshold, omega=omega
                )
                agent.upload_gate_passed = bool(gate_passed)
                agent.metric_trigger_reached = True
                if gate_passed:
                    updates.append(agent.get_local_update(omega=omega))
                    overhead += 1
                    counts["uploads"] += 1
            for update in updates:
                if raw:
                    database.upload_selection_without_checking(pair, update)
                else:
                    database.upload_strategy_2(pair, update)
            if upload_callback is not None:
                upload_callback(pair, t, [agents[c].upload_gate_passed for c in candidates])
            if record_quality_history:
                after_quality = float(database.request_value_strategy2(pair))
                database.quality_history[pair].append({'time': float(t), 'Q_QDB': after_quality})
                for c in candidates:
                    agents[c].upload_qdb_quality_after = after_quality

        if event_callback is not None:
            event_callback(t, stas, aps)

    learning_performance, _, best, worst = reward_metrics(agents)
    database.training_steps = len(times)
    database.training_end_time = float(times[-1]) if times else None
    database.approximate_rewards = approximate
    result = overhead, learning_performance, transitions, stas, aps, agents, best, worst
    return (*result, database) if return_qdb else result


def simulate_max_RSSI_association(scenario, horizon=-1):
    """Run max-RSSI on the base grid, with the same master-event cutoff.

    Saved scenarios predating the response-time model keep their old schedule.
    Departures and AP shutdowns still disconnect links at their physical times.
    """
    times = decision_times(scenario, horizon)
    stas, aps = copy.deepcopy((scenario["STAs"], scenario["APs"]))
    configure_python_radio(aps, scenario['simulation_params'])
    timed = scenario.get("response_time_model") == RESPONSE_TIME_MODEL
    for t in dict.fromkeys([0, *times]):
        for sta in stas:
            if sta.connected_ap is not None and (
                not sta.is_active(t) or not sta.connected_ap.is_active(t)
            ):
                sta.assign_to_ap(None, t)
        if timed and not is_grid_time(t, scenario["simulation_params"]["time_step"]):
            continue
        basic_association_decision(
            [sta for sta in stas if sta.is_active(t)],
            [ap for ap in aps if ap.is_active(t)], t,
        )
    return stas, aps

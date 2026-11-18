"""Shared single-class training, max-RSSI fallback, and scenario caching.

Used by Experiment 1 and calibration diagnostics; no work runs on import.
"""
from pathlib import Path
from numbers import Integral, Real
import random
import torch
from experiment_pipeline import Generate as generate_and_save_scenario
import copy
import pickle
from datetime import datetime
from response_timing import RESPONSE_TIME_MODEL
from bisect import bisect_right
import numpy as np
from architectures import class_architectures
from response_timing import is_grid_time
from simulation import decision_times, simulate_collaboration
from spatial_reuse_dqn.network_environment import NetworkSREnvironment
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from utils import basic_association_decision
from threshold_sequences import validate_threshold_sequences
from scenario_duration import training_duration_metadata

def generation_signature(params, seed):
    # Exclude only known training-only settings; unknown/new settings invalidate
    # the cache conservatively. Target selection is separate from class horizons.
    return {
        "version": 3,
        "seed": seed,
        "response_time_model": RESPONSE_TIME_MODEL,
        "sr_schedule_version": SR_SCHEDULE_VERSION,
        "parameters": copy.deepcopy({key: value for key, value in params.items()
                                    if key not in ("beta", "radio_backend", "ns3", "python_radio_model")}),
    }


def scenario_duration_complete(candidate, params):
    duration = params["simulation_time_horizon"]
    return (candidate.get("stopping_reason") == "duration_reached"
            and candidate.get("stopping_time") == duration
            and candidate.get("generated_duration") == duration)


def load_or_generate_experiment_scenario(params, seed, target_class, folder, *,
                                        signature_function=None):
    """Use the shared cache, optionally with an experiment-specific key policy."""
    signature_function = generation_signature if signature_function is None else signature_function
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signature = signature_function(params, seed)
    # Filenames encode generation time. Check only the latest one, as requested.
    saved_files = sorted(folder.glob("*.pkl"), key=lambda path: path.name)
    latest = saved_files[-1] if saved_files else None
    candidate = None
    if latest is not None:
        print("Checking latest scenario:", latest)
        try:
            with latest.open("rb") as stream:
                candidate = pickle.load(stream)
        except (OSError, EOFError, pickle.UnpicklingError, ImportError, AttributeError,
                ValueError, TypeError) as error:
            print(f"Cannot load this scenario ({type(error).__name__}); generating a new one.")
        if isinstance(candidate, dict):
            compatible = (
                candidate.get("experiment_generation_signature") == signature
                and signature_function(candidate.get("simulation_params", {}),
                                         candidate.get("experiment_seed")) == signature
                and scenario_duration_complete(candidate, params)
            )
            if compatible:
                # Refresh reward/training settings without altering the stored file.
                candidate["simulation_params"].update(copy.deepcopy(params))
                candidate["experiment_target_class"] = tuple(target_class)
                print("Loaded compatible scenario:", latest)
                return candidate, latest
            print("Latest scenario is incompatible or incomplete; generating a new one.")
    else:
        print("No saved scenario yet; generating the first one.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Avoid an additional duplicate save in the shared scenarios/ folder.
    candidate = generate_and_save_scenario(params, save=False)
    if not scenario_duration_complete(candidate, params):
        raise RuntimeError("Generated scenario did not cover the requested duration; it was not cached.")
    candidate["experiment_seed"] = seed
    candidate["experiment_target_class"] = tuple(target_class)
    candidate["experiment_generation_signature"] = signature
    destination = folder / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f") + ".pkl")
    temporary = destination.with_suffix(".pkl.tmp")
    # Only complete writes receive a .pkl extension and become cache candidates.
    with temporary.open("xb") as stream:
        pickle.dump(candidate, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(destination)
    print("Generated and saved scenario:", destination)
    return candidate, destination


def class_upload_times(scenario, target_class, horizon=None):
    """Sorted class triggering instants; simultaneous uploads share one threshold."""
    target = tuple(target_class)
    if (len(target) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
                              for v in target)
            or target not in class_architectures(scenario['simulation_params'])):
        raise ValueError('target_class must be a learned (STAs, APs) class within controller_capacity')
    templates = scenario['subcontrollers_agents']
    return [t for t in decision_times(scenario, horizon)
            if any(key in templates and tuple(templates[key].MDP_class) == target
                   and templates[key].upload_instant == t
                   for key in scenario['decision_times_dict'][t])]


def validate_class_sequence(scenario, target_class, sequence, horizon=None):
    """Require one finite threshold per class trigger, without an implicit fallback."""
    target = tuple(target_class)
    times = class_upload_times(scenario, target, horizon)
    sequences = {pair: [] for pair in class_architectures(scenario['simulation_params'])}
    sequences[target] = sequence
    values = validate_threshold_sequences(scenario, sequences)[target]
    if len(values) != len(times):
        raise ValueError(f'sequence needs {len(times)} thresholds for class {target}, '
                         f'one per triggering instant; received {len(values)}')
    return values


def scenario_through_class_horizon(scenario, target_class, triggering_horizon):
    """Return the prefix ending at the first class trigger strictly beyond H.

    A class trigger is one scheduled upload instant, regardless of how many
    controllers upload or pass the gate there. Process the complete H+1 batch,
    then no later simulation step. Keeping every earlier master instant preserves
    the original indices used by the saved AP cluster-membership histories.
    The source scenario and its nodes are not modified.
    """
    if (isinstance(triggering_horizon, (bool, np.bool_))
            or not isinstance(triggering_horizon, Integral) or triggering_horizon < 0):
        raise ValueError('triggering_horizon must be a nonnegative integer')
    triggers = class_upload_times(scenario, target_class)
    if len(triggers) <= triggering_horizon:
        raise ValueError(f'Class {tuple(target_class)} has only {len(triggers)} triggering instants; '
                         f'exceeding horizon {triggering_horizon} requires {triggering_horizon + 1}. '
                         'Reduce the horizon or supply a scenario with more class triggers.')
    stop_time = triggers[triggering_horizon]
    prefix = dict(scenario)
    prefix['decision_times_dict'] = {
        t: scenario['decision_times_dict'][t] for t in sorted(scenario['decision_times_dict'])
        if t <= stop_time
    }
    return prefix, {
        'target_class': tuple(target_class), 'triggering_horizon': int(triggering_horizon),
        'triggering_events': int(triggering_horizon) + 1,
        'training_steps': len(prefix['decision_times_dict']), 'training_end_time': float(stop_time),
    }


def single_class_fallback(scenario, target_class, fixed_cca_dbm):
    """Build the max-RSSI fallback for non-target training clusters."""
    params = scenario['simulation_params']
    templates = {key: agent for key, agent in scenario['subcontrollers_agents'].items()
                 if target_class is None or agent.MDP_class == tuple(target_class)}
    master_times = sorted(scenario['decision_times_dict'])
    histories = {ap.ap_id: (sorted(ap.cluster_membership_history), ap.cluster_membership_history)
                 for ap in scenario['APs']}
    def before_event(t, stas, aps):
        for node in (*stas, *aps):
            node.CCA_threshold = float(fixed_cca_dbm)
        if not is_grid_time(t, params['time_step']):
            return []
        # A template owns its membership until the next transition, even if its
        # last scheduled interaction/upload occurred earlier than that boundary.
        protected = set()
        for agent in templates.values():
            end = getattr(agent, 'membership_end_time', agent.upload_instant)
            final = end == master_times[-1]
            if agent.first_decision_time <= t and (t < end or (final and t == end)):
                protected.update(agent.controlled_stas)
        active_aps = [ap for ap in aps if ap.is_active(t)]
        fallback_stas = [sta for sta in stas if sta.is_active(t) and sta.sta_id not in protected]
        if not active_aps:
            basic_association_decision(fallback_stas, [], t)
            return [(sta.sta_id, None) for sta in fallback_stas]
        step = bisect_right(master_times, t) - 1
        groups, ap_clusters = {}, {}
        for ap in active_aps:
            keys, labels = histories[ap.ap_id]
            index = bisect_right(keys, step) - 1
            if index < 0:
                raise ValueError(f'Missing partition history for AP {ap.ap_id}')
            cluster = labels[keys[index]]
            groups.setdefault(cluster, []).append(ap)
            ap_clusters[ap.ap_id] = cluster
        xy = np.array([ap.position for ap in active_aps])
        for sta in fallback_stas:
            nearest = int(np.argmin(np.linalg.norm(xy - sta.get_position(t), axis=1)))
            choices = groups[ap_clusters[active_aps[nearest].ap_id]]
            basic_association_decision([sta], choices, t)

        return [(sta.sta_id, None if sta.connected_ap is None else sta.connected_ap.ap_id)
                for sta in fallback_stas]

    return before_event


def simulate_single_mdp_class(scenario, target_class=(5, 3), *, threshold=0.,
                              omega=0., horizon=-1, fixed_cca_dbm=-82., seed=42,
                              progress=True, threshold_sequence=None, simulation_duration=None):
    """Run true Strategy 2 only for target-class controller intervals.

    Other clusters use max-RSSI within their current saved AP partition on the
    base time_step grid. Target STAs retain their learned associations between
    their class-specific responses, through the end of membership (not just the
    final local response). No other class initializes a learner or uploads.

    The original QDB, architecture dispatch, episode bookkeeping, rewards and
    admission gate are reused unchanged. A constant threshold also applies after
    its sequence is exhausted. SR uses the existing radio kernel with constant CCA, no
    SR agents/federation. Radio statistics are separate from RAPSOVA rewards.
    Histories report running sums and completed episode sums separately; partial
    episodes are retained explicitly rather than presented as completed episodes.
    The caller's source scenario is not modified.
    """
    from scenario_duration import simulation_prefix
    original = scenario
    scenario = simulation_prefix(scenario, simulation_duration)
    if threshold_sequence is not None and scenario is not original:
        if len(threshold_sequence) == len(class_upload_times(original, target_class, horizon)):
            threshold_sequence = threshold_sequence[:len(class_upload_times(scenario, target_class, horizon))]
    if threshold_sequence is not None:
        if scenario['simulation_params'].get('radio_backend') == 'ns3':
            raise ValueError('Single-class threshold sequences currently require the Python backend')
        threshold_sequence = validate_class_sequence(scenario, target_class, threshold_sequence, horizon)
    if scenario['simulation_params'].get('radio_backend') == 'ns3':
        from ns3_backend.experiment import simulate_single_mdp_class as run_ns3
        return run_ns3(scenario, target_class, threshold=threshold, omega=omega,
                       horizon=horizon, fixed_cca_dbm=fixed_cca_dbm, seed=seed, progress=progress)
    target_class = tuple(target_class)
    if (len(target_class) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral)
                                     for v in target_class)):
        raise ValueError('target_class must contain two integers: (STAs, APs)')
    params = scenario['simulation_params']
    if target_class not in class_architectures(params):
        raise ValueError('target_class is outside controller_capacity')
    if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
            or not np.isfinite(threshold)):
        raise ValueError('threshold must be a finite real number')
    if (isinstance(fixed_cca_dbm, (bool, np.bool_)) or not isinstance(fixed_cca_dbm, Real)
            or not np.isfinite(fixed_cca_dbm)):
        raise ValueError('fixed_cca_dbm must be finite')
    if scenario.get('sr_schedule_version') != SR_SCHEDULE_VERSION:
        raise ValueError('This experiment requires a generated scenario with SR slot metadata')
    times = decision_times(scenario, horizon)
    if not times:
        raise ValueError('Training prefix must contain at least one master event')
    templates = {key: agent for key, agent in scenario['subcontrollers_agents'].items()
                 if agent.MDP_class == target_class}

    # Retain every original event index; only filter which controllers may learn.
    prepared = dict(scenario)
    prepared['subcontrollers_agents'] = templates
    prepared['decision_times_dict'] = {
        t: [key for key in ids if key in templates]
        for t, ids in scenario['decision_times_dict'].items()}
    prepared['Free_STAs'] = {}  # The experiment's max-RSSI callback handles all other STAs.
    sequences = {pair: [float(threshold)] for pair in class_architectures(params)}
    maxima = dict.fromkeys(sequences, float(threshold))
    if threshold_sequence is not None:
        # Validation covers every trigger; the fallback is never consumed.
        sequences[target_class] = threshold_sequence
    visits = {key: [] for key in templates}
    radio = NetworkSREnvironment(params, history_length=10, seed=seed)
    radio_statistics = {'completed_slots': 0, 'delivered_megabits': 0.}
    last_time = times[-1]

    before_event = single_class_fallback(scenario, target_class, fixed_cca_dbm)

    def after_event(t, stas, aps):
        for key in dict.fromkeys(prepared['decision_times_dict'][t]):
            visits[key].append(float(t))
        if t in scenario['sr_decision_times_dict'] and t + radio.dt <= last_time + 1e-12:
            row = radio.step(t, stas, aps, {}, initial_cca_dbm=float(fixed_cca_dbm))
            radio_statistics['completed_slots'] += 1
            radio_statistics['delivered_megabits'] += row['network_throughput_mbps'] * radio.dt

    result = simulate_collaboration(
        prepared, threshold_sequences=sequences, max_thresholds=maxima,
        omega=omega, horizon=horizon, approximate=False, return_qdb=True,
        before_event_callback=before_event, event_callback=after_event, progress=progress,
        record_quality_history=True)
    overhead, instability, transitions, stas, aps, agents, best, worst, qdb = result
    history = []
    for key in sorted(agents, key=lambda key: (agents[key].first_decision_time, key)):
        agent = agents[key]
        if not visits[key]:
            continue
        rewards = np.asarray(agent.rewards_history, dtype=float)
        instants = np.asarray(visits[key], dtype=float)
        if len(rewards) != len(instants):
            raise RuntimeError('Subcontroller reward and decision histories are misaligned')
        completed = np.asarray(agent.cumulative_rewards_history, dtype=float)
        episode_ends = np.arange(1, len(completed) + 1) * agent.episode_length - 1
        history.append({
            'visit': len(history) + 1, 'identifier': key, 'MDP_class': agent.MDP_class,
            'architecture': agent.architecture, 'STA_ids': tuple(agent.controlled_stas),
            'AP_ids': tuple(agent.controlled_aps), 'start_time': agent.first_decision_time,
            'membership_end_time': getattr(templates[key], 'membership_end_time', agent.upload_instant),
            'last_decision_time': float(instants[-1]), 'scheduled_upload_time': agent.upload_instant,
            'scheduled_upload_reached': agent.upload_instant in visits[key],
            # For a truncated visit, this is the quality at its last observed decision.
            'Q_local': (agent.upload_local_quality if hasattr(agent, 'upload_local_quality')
                        else float(agent.compute_associated_value_strategy_2(omega))),
            'Q_QDB_before_upload': getattr(agent, 'upload_qdb_quality_before', None),
            'Q_QDB_after_upload': getattr(agent, 'upload_qdb_quality_after', None),
            'upload_gate_passed': getattr(agent, 'upload_gate_passed', None),
            'decision_times': instants, 'rewards': rewards,
            'running_cumulative_rewards': np.cumsum(rewards),
            'cumulative_rewards': completed.copy(),
            'episode_end_times': instants[episode_ends],
            'partial_episode_rewards': np.asarray(agent.current_episode_rewards, dtype=float).copy(),
            'total_reward': float(rewards.sum()), 'interactions': len(rewards),
            'optimizer_updates': agent.agent.step_count,
        })
    return {**training_duration_metadata(scenario), 'target_class': target_class, 'threshold': float(threshold),
            'fixed_cca_dbm': float(fixed_cca_dbm), 'history': history,
            'subcontrollers': {key: agent for key, agent in agents.items() if visits[key]},
            'qdb': qdb, 'STAs': stas, 'APs': aps, 'uploads': overhead,
            'instability': instability, 'transitions': transitions,
            'training_steps': qdb.training_steps, 'training_end_time': qdb.training_end_time,
            'fixed_cca_statistics': radio_statistics,
            'qdb_quality_history': list(qdb.quality_history[target_class])}

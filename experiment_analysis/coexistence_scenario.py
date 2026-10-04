"""Scenario caching and target-class fallback for the Experiment 2 notebook.

Retains Experiment 1's physical scenario/cache and cluster-boundary conventions.
"""
import copy
import pickle
import random
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from scenario_generation import generate_and_save_scenario
from response_timing import RESPONSE_TIME_MODEL, is_grid_time
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from utils import basic_association_decision

def generation_signature(params, seed):
    # Exclude only known training-only settings; unknown/new settings invalidate
    # the cache conservatively. Target selection is separate from class horizons.
    return {
        "version": 3,
        "seed": seed,
        "response_time_model": RESPONSE_TIME_MODEL,
        "sr_schedule_version": SR_SCHEDULE_VERSION,
        "parameters": copy.deepcopy({key: value for key, value in params.items()
                                    if key not in ("beta", "radio_backend", "ns3", "python_radio_model", "reward_mode", "coupled_radio", "training_device")}),
    }


def scenario_duration_complete(candidate, params):
    duration = params["simulation_time_horizon"]
    return (candidate.get("stopping_reason") == "duration_reached"
            and candidate.get("stopping_time") == duration
            and candidate.get("generated_duration") == duration)


def load_or_generate_experiment_scenario(params, seed, target_class, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signature = generation_signature(params, seed)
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
                and generation_signature(candidate.get("simulation_params", {}),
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

from pathlib import Path
import copy
import time
import pickle
import numpy as np
from tqdm.auto import trange
from sklearn.metrics.pairwise import euclidean_distances

from utils import update_closest_APs, partitioning_APs, partitioning_stas
from ap_placement import positions_from_params
from nodes import STA, AP
from ap_activation import ap_activation_intervals, validate_ap_means
from sta_arrivals import STAArrivals, validate_sta_means
from mobility import field_from_params, regions_from_params

from architectures import architecture_classes, class_architectures
from scenario_duration import duration_parameters
from response_timing import apply_response_timing, regular_grid_times
from spatial_reuse_dqn.scheduling import add_sr_schedule, validate_sr_parameters


def scenario_initialization(simulation_params,
                            AP_placement_function=None,
                            *, mobility_field=None):
    """
    This functions defines the STA and AP objects of the simulated WLAM given the corresponding parameters
    """
    alpha_2, alpha_3 = validate_ap_means(
        simulation_params["alpha_2"], simulation_params["alpha_3"]
    )
    alpha_4, alpha_5 = validate_sta_means(
        simulation_params["alpha_4"], simulation_params["alpha_5"]
    )
    if mobility_field is None:
        mobility_field = field_from_params(simulation_params)
    simulation_time_horizon = simulation_params["simulation_time_horizon"]
    regions = regions_from_params(simulation_params)

    time_step = simulation_params["time_step"]

    ap_base_params = simulation_params["ap_base_params"]
    sta_base_params = simulation_params["sta_base_params"]

    channel_freqs = simulation_params["channel_freqs"]

    
    APs = []
    STAs = []

    AP_positions = positions_from_params(simulation_params, AP_placement_function)

    print("Generating APs")
    for i in trange(len(AP_positions)):
        activation_durations = ap_activation_intervals(
            simulation_time_horizon, alpha_2, alpha_3
        )
    
        APs.append(
            AP(i,
            AP_positions[i],
            activation_durations,
            channel_freqs[np.random.choice(list(channel_freqs.keys()))],
            ap_base_params['bandwidth'],
            ap_base_params['tx_power'],
            ap_base_params['psd_noise'],
            ap_base_params['shadowing_loss'],
            ap_base_params['breakpoint_dist']
            )
        )

    print("Generating STAs")
    arrivals = STAArrivals(alpha_4, alpha_5)
    while arrivals.next_arrival < simulation_time_horizon:
        arrival, sojourn = arrivals.pop_next()
        STAs.append(STA(
            sta_id=len(STAs), arrival_time=arrival, sojourn_period=sojourn,
            area=regions.sample(),
            data_rates=sta_base_params['data_rates'], time_step=time_step,
            alpha_6=simulation_params["alpha_6"], mobility_field=mobility_field,
            trajectory_horizon=min(sojourn, simulation_time_horizon - arrival),
        ))

    return STAs, APs


def scenario_generation(STAs, APs, simulation_params, *, partition_function=None):
    """
    To identify the decision times of sub-controllers
    The function also traces the trajectory of the STAs
    """
    
    time_step = simulation_params["time_step"]
    simulation_time_horizon = simulation_params["simulation_time_horizon"]
    controller_capacity = simulation_params["controller_capacity"]

    D = {} # characterization of the subcontrollers
    Clusters = {} # a binding between the decision makers and the STAs and APs they manage
    Free_STAs = {}  # to track the STAs that are not under the control of a sub-controller
                    # the dictionary shows the binding between the STAs and their closest APs

    print("Scenario generation")
    # Preserve continuous AP transitions alongside the STA decision grid.
    Y = sorted({0.0} | {
        float(t) for ap in APs for interval in ap.activation_durations for t in interval
        if 0 <= t < simulation_time_horizon
    })
    grid = set(regular_grid_times(0, simulation_time_horizon, time_step))
    sta_events = {
        t for sta in STAs for t in (sta.arrival_time, sta.arrival_time + sta.sojourn_period)
        if 0 <= t < simulation_time_horizon
    }
    mobility_events = {
        t for sta in STAs if getattr(sta, '_mobility', None) is not None
        for t in sta.trajectory if 0 <= t < simulation_time_horizon
    }
    timeline = sorted(grid | set(Y) | sta_events | mobility_events | {float(simulation_time_horizon)})
    h = -1
    previous_aps = None
    for p in trange(len(timeline)):
        t = timeline[p]
        active_APs = [ap for ap in APs if ap.is_active(t)]
        ap_ids = tuple(ap.ap_id for ap in active_APs)
        if ap_ids != previous_aps:
            previous_aps = ap_ids
            h += 1
            D[h] = {}
            Clusters[h] = {}
            APs_subsets = (partitioning_APs(active_APs, max_aps=controller_capacity[1])
                          if partition_function is None else partition_function(active_APs, t))
            number_of_clusters = len(APs_subsets)
            
            last_transition_instant_index = [-1]*number_of_clusters

            for i in range(number_of_clusters):
                D[h][i] = {}
                Clusters[h][i] = {}
                for ap in APs_subsets[i]: 
                    ap.cluster_membership_history[p] = i
            
        active_STAs = [sta for sta in STAs if sta.is_active(t)]
        update_closest_APs(active_STAs, active_APs, t)
        STAs_subsets = partitioning_stas(active_STAs, APs_subsets) 

        Free_STAs[t] = [] if active_APs else [(sta.sta_id, None) for sta in active_STAs]

        # identify next response times
        for i in range(number_of_clusters):
            
            n = len(STAs_subsets[i])
            m = len(APs_subsets[i])
            
            if last_transition_instant_index[i] == -1:
                last_transition_instant_index[i] = 0
                STAs_subset_ids = [sta.sta_id for sta in STAs_subsets[i]]
                APs_subset_ids = [ap.ap_id for ap in APs_subsets[i]]
                Clusters[h][i][0] = [STAs_subset_ids, APs_subset_ids]
                if 2 <= n <= controller_capacity[0] and 2 <= m <= controller_capacity[1]:
                    D[h][i][last_transition_instant_index[i]] = [(n, m), t]

                    
            # A replacement STA needs a fresh controller even when n is unchanged.
            if [sta.sta_id for sta in STAs_subsets[i]] != Clusters[h][i][last_transition_instant_index[i]][0]:
                last_transition_instant_index[i] += 1 
                STAs_subset_ids = [sta.sta_id for sta in STAs_subsets[i]]
                APs_subset_ids = [ap.ap_id for ap in APs_subsets[i]]
                Clusters[h][i][last_transition_instant_index[i]] = [STAs_subset_ids, APs_subset_ids]
                if 2 <= n <= controller_capacity[0] and 2 <= m <= controller_capacity[1]:
                    D[h][i][last_transition_instant_index[i]] = [(n, m), t]


            # RL interaction instant        
            if 2 <= n <= controller_capacity[0] and 2 <= m <= controller_capacity[1]:
                D[h][i][last_transition_instant_index[i]].append(t)
            else:
                for sta in STAs_subsets[i]:
                    best = max(APs_subsets[i], key=lambda ap: ap.calculate_rssi(sta.get_position(t)))
                    Free_STAs[t].append((sta.sta_id, best.ap_id))
        
        # move the active STAs
        # for sta in active_STAs:
        #     sta.move(t)
            
    return D, Clusters, Free_STAs, Y


def decision_times(STAs, APs, simulation_params, *, partition_function=None):
    selected_architectures = class_architectures(simulation_params)
    D, Clusters, Free_STAs, Y = scenario_generation(
        STAs, APs, simulation_params, partition_function=partition_function)
        
    subcontrollers_decision_times = []
    subcontrollers_agents = {}

    print("Sub-controllers decision times")
    for h in trange(len(D)):
        for i in D[h].keys():
            for j in D[h][i].keys():
                if len(D[h][i][j]) > 2:
                    _, _, subcontroller_class = architecture_classes(
                        selected_architectures[D[h][i][j][0]]
                    )
                    subcontrollers_decision_times += [[t, (h, i, j)] for t in D[h][i][j][2:]]
                    subcontrollers_agents[(h, i, j)] = subcontroller_class(
                        identifier = (h, i, j),
                        first_decision_time = D[h][i][j][2],
                        upload_instant = D[h][i][j][-1],
                        controlled_stas = Clusters[h][i][j][0],
                        controlled_aps = Clusters[h][i][j][1],
                        n_interactions = len(D[h][i][j][2:]),
                        episode_length = 100
                        )
            
    decision_times_dict = {t: [] for t in Free_STAs}
    for t, (h, i, j) in subcontrollers_decision_times:
        if t not in decision_times_dict:
            decision_times_dict[t] = []
        decision_times_dict[t].append((h, i, j))

    return decision_times_dict, Clusters, subcontrollers_agents, Free_STAs, simulation_params


def generate_and_save_scenario(simulation_params,
                               AP_placement_function=None, *, generation_steps=None, save=True):
    """Generate a fixed-duration scenario; default duration is 100 seconds.

    simulation_time_horizon is elapsed physical time in seconds. Occurrence and
    SR-round counts are diagnostics only and never extend the duration. Legacy
    occurrence-horizon fields are discarded; they do not control stopping.
    Physical events, class response times, and SR slots retain their clocks.
    save=False lets an experiment add metadata and save in its own cache folder.
    """
    if generation_steps is not None:
        raise ValueError('Set simulation_time_horizon in seconds instead of generation_steps')
    params = duration_parameters(simulation_params)
    class_architectures(params)
    if params.get('sr_enabled', False):
        validate_sr_parameters(params)
    mobility_field = field_from_params(params)
    STAs, APs = scenario_initialization(
        params, AP_placement_function=AP_placement_function, mobility_field=mobility_field,
    )
    scenario = build_scenario_from_nodes(STAs, APs, params, mobility_field=mobility_field)

    if not save:
        return scenario

    return _save_generated_scenario(scenario)


def build_scenario_from_nodes(STAs, APs, params, *, mobility_field=None, partition_function=None):
    """Build controller clocks from supplied physical nodes, optionally retaining partitions."""
    times, clusters, agents, free_stas, params = decision_times(
        STAs, APs, params, partition_function=partition_function)
    # Count entries for display only, including transitions through unmanaged classes.
    counts = dict.fromkeys(class_architectures(params), 0)
    observations = []
    for partition, groups in clusters.items():
        for cluster, intervals in groups.items():
            previous_pair = None
            for interval, (sta_ids, ap_ids) in intervals.items():
                pair = (len(sta_ids), len(ap_ids))
                key = (partition, cluster, interval)
                if pair != previous_pair and pair in counts and key in agents:
                    counts[pair] += 1
                    observations.append((agents[key].first_decision_time, (partition, cluster), pair))
                previous_pair = pair
    scenario = apply_response_timing({
        "STAs": STAs, "APs": APs, "decision_times_dict": times,
        "Clusters": clusters, "subcontrollers_agents": agents,
        "Free_STAs": free_stas, "simulation_params": params,
        "mobility_field": mobility_field, "mdp_observation_counts": counts,
        "mdp_observations": sorted(observations),
        "stopping_time": params['simulation_time_horizon'],
        "generated_duration": params['simulation_time_horizon'],
        "stopping_reason": 'duration_reached',
    })

    scenario = add_sr_schedule(scenario)

    return scenario


def _save_generated_scenario(scenario):
    scenarios_folder = Path.cwd() / "scenarios"
    scenarios_folder.mkdir(parents=True, exist_ok=True)
    filename = time.strftime("scenario_%Y-%m-%d_%H-%M-%S") + f"_{time.time_ns() % 1000000000:09d}.pkl"
    from scenario_cache import save_scenario
    save_scenario(scenario, scenarios_folder / filename)
    return scenario


def load_scenario(filename="scenario.pkl"):
    """
    Loads the stored scenario and returns the same elements as decision_times(...).
    """
    from scenario_cache import resolve_scenario_path
    with resolve_scenario_path(filename).open("rb") as f:
        scenario = pickle.load(f)

    return scenario



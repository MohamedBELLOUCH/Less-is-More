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
from scenario_horizons import generate_class_limited_scenario
from response_timing import apply_response_timing, regular_grid_times
from spatial_reuse_dqn.scheduling import add_sr_schedule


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


def scenario_generation(STAs, APs, simulation_params):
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
    timeline = sorted(grid | set(Y) | sta_events | mobility_events)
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
            APs_subsets = partitioning_APs(active_APs, max_aps=controller_capacity[1])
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


def decision_times(STAs, APs, simulation_params):
    selected_architectures = class_architectures(simulation_params)
    D, Clusters, Free_STAs, Y = scenario_generation(STAs, APs, simulation_params)
        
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
    """Generate and save one scenario shared by all strategy comparisons.

    With ``mdp_horizons={(n, m): H, ...}``, generate incrementally until each
    class has been observed strictly more than H times across all clusters.
    There is no fixed simulated end time in that mode. An optional
    ``max_generation_steps`` aborts with an error if some targets remain unmet.
    Legacy parameters with only ``simulation_time_horizon`` still work.
    Physical events retain their original resolution. Learned policies respond
    every time_step + m**n/4000 seconds within each membership interval; max-RSSI
    fallback responds on the time_step grid. Regenerate old saved scenarios to
    adopt these clocks. Inserting response events does not change class horizons.
    sr_enabled additionally saves per-AP SR assignments on sr_time_step slots.
    SR horizons count scheduled aggregation rounds every sr_upload_frequency
    completed SR slots, independently of AP activity or upload acceptance.
    generation_steps optionally saves an explicit bounded physical-event prefix;
    unmet horizons remain recorded as unmet, rather than claimed complete.
    Default placement is Neyman-Scott: N_APs is the expected count (zeta),
    alpha_1 controls clustering, and ap_placement_sigma is the offspring radius.
    An explicit AP_placement_function(count, window) overrides this placement.
    save=False returns the generated scenario without writing a file, allowing
    an experiment notebook to add metadata and save it in its own cache folder.
    """
    params = copy.deepcopy(simulation_params)
    if "mdp_horizons" in params:
        scenario = generate_class_limited_scenario(
            params, AP_placement_function, generation_steps=generation_steps
        )
    else:
        if generation_steps is not None:
            raise ValueError('generation_steps requires mdp_horizons; use simulation_time_horizon otherwise')
        mobility_field = field_from_params(params)
        STAs, APs = scenario_initialization(
            params, AP_placement_function=AP_placement_function,
            mobility_field=mobility_field,
        )
        times, clusters, agents, free_stas, params = decision_times(STAs, APs, params)
        scenario = apply_response_timing({
            "STAs": STAs, "APs": APs, "decision_times_dict": times,
            "Clusters": clusters, "subcontrollers_agents": agents,
            "Free_STAs": free_stas, "simulation_params": params,
            "mobility_field": mobility_field,
            "stopping_time": params['simulation_time_horizon'],
        })

    scenario = add_sr_schedule(scenario)

    if not save:
        return scenario

    scenarios_folder = Path.cwd() / "scenarios"
    scenarios_folder.mkdir(parents=True, exist_ok=True)
    filename = time.strftime("scenario_%Y-%m-%d_%H-%M-%S") + f"_{time.time_ns() % 1000000000:09d}.pkl"
    with (scenarios_folder / filename).open("wb") as stream:
        pickle.dump(scenario, stream)
    return scenario


def load_scenario(filename="scenario.pkl"):
    """
    Loads the stored scenario and returns the same elements as decision_times(...).
    """
    with open(filename, "rb") as f:
        scenario = pickle.load(f)

    return scenario


def basic_association_decision(stas, aps, t):
    closest_APs = np.zeros(len(stas))
    distances = euclidean_distances([sta.get_position(t) for sta in stas],
                                    [ap.position for ap in aps])
    closest_APs = np.argmin(distances, axis = 1)
    for i in range(len(stas)):
        stas[i].assign_to_ap(aps[closest_APs[i]], t)

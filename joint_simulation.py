"""Joint RAPSOVA load balancing and channel-wise federated spatial reuse."""

import copy
from dataclasses import replace

import numpy as np
import torch
from tqdm.auto import tqdm

from network_evaluation import evaluate_network_policies, network_evaluation_window
from response_timing import is_grid_time
from simulation import simulate_collaboration, decision_times
from spatial_reuse_dqn.agent import InstantDQNAgent
from spatial_reuse_dqn.network_controller import ChannelSRController
from spatial_reuse_dqn.federation import _broadcast
from utils import matrix_representation


def simulate_rapsova_sr(scenario, *, threshold_sequences, sr_threshold_sequences,
                        max_thresholds=None, sr_max_thresholds=None,
                        training_steps=-1, omega=0., progress=True, **sr_options):
    """Train both frameworks on one master timeline and one shared node graph.

    RAPSOVA keeps its architecture routing, load-balancing reward, response clocks
    and Strategy-2 QDB admission. SR uses delivered throughput in the existing
    lightweight MAC/PHY model with cross-channel powers masked to zero. Radio
    activity/associations are sampled at each SR boundary and held for its slot.
    Communication has no simulated delay. This is a slotted approximation, not
    packet-level CSMA/CA. No local SR model replaces a channel global model except
    through a scheduled, accepted federation round.
    """
    times = decision_times(scenario, training_steps)
    if not times:
        raise ValueError('Joint training requires at least one master event')
    # End on a slot boundary: no speculative queue service or partial reward
    # crosses from training into the frozen evaluation window.
    dt = float(scenario['simulation_params']['sr_time_step'])
    boundaries = [t for t in times if is_grid_time(t, dt)]
    if not boundaries:
        raise ValueError('Training prefix contains no SR slot boundary')
    times = [t for t in times if t <= boundaries[-1]]
    controller = ChannelSRController(scenario, sr_threshold_sequences, sr_max_thresholds,
                                     **sr_options)
    controller.end_time = float(times[-1])
    result = simulate_collaboration(
        scenario, threshold_sequences=threshold_sequences, max_thresholds=max_thresholds,
        omega=omega, horizon=len(times), approximate=False, return_qdb=True,
        event_callback=controller, progress=progress,
    )
    overhead, instability, transitions, stas, aps, agents, best, worst, qdb = result
    controller.finish_slot(times[-1], aps)
    return {
        'scenario': scenario, 'qdb': qdb, 'STAs': stas, 'APs': aps,
        'rapsova_agents': agents, 'rapsova_uploads': overhead,
        'rapsova_instability': instability, 'rapsova_transitions': transitions,
        'sr_controller': controller, 'sr_global_models': controller.snapshot(),
        'sr_history': controller.history, 'sr_reward_history': controller.reward_history,
        'sr_federation_events': controller.federation_events,
        'training_steps': len(times), 'training_end_time': float(times[-1]),
    }


def evaluate_rapsova_sr(training, *, duration=10., progress=True, seed=43):
    """Use exactly the RAPSOVA toy evaluator's throughput/fairness protocol.

    Reported throughput is load-shared Shannon Mbps per active STA, averaged on
    the base time_step grid. Jain fairness uses required-rate sums per AP within
    each saved cluster, then means across clusters and decision instants. The
    first unprocessed master event starts the window; demand sampling, association
    inference, QDB loading, and empty-network conventions all come from the SAME
    evaluate_network_policies function used by RAPSOVA_toy_experiments.ipynb.

    SR diagnostics replay the associations produced by that untouched evaluator
    on independent node copies. Separate delivered UL+DL rates remain data in
    sr_radio_history and mean_delivered_throughput_mbps; they never replace the
    primary metrics. The theoretical metric itself has no CCA/MAC dependence.
    All SR policies load committed channel globals. No training, replay insertion,
    upload, or federation occurs, and the saved training state is preserved.
    """
    scenario, controller = training['scenario'], training['sr_controller']
    start, end, times = network_evaluation_window(scenario, training['qdb'].training_steps, duration)
    arms = {}

    def observe(method, t, stas, aps):
        if method not in arms:
            frozen_sr = {}
            for i, (channel, state) in enumerate(training['sr_global_models'].items()):
                agent = InstantDQNAgent(replace(controller.config, seed=seed + i))
                _broadcast([agent], state)
                agent.online_network.eval().requires_grad_(False)
                frozen_sr[channel] = agent
            arms[method] = {
                'radio': copy.deepcopy(controller.environment), 'agents': frozen_sr,
                'thresholds': copy.deepcopy(controller.thresholds) if method == 'RAPSOVA' else {},
                'visits': copy.deepcopy(controller.visits), 'history': [],
            }
        # Only complete, generated SR slots are simulated. They are diagnostic
        # samples; the shared evaluator independently owns the metric grid.
        if t not in scenario['sr_decision_times_dict'] or t + controller.dt > end + 1e-12:
            return
        arm = arms[method]
        if method == 'RAPSOVA':
            active_stas = [sta for sta in stas if sta.is_active(t)]
            for ap in aps:
                if not ap.is_active(t):
                    continue
                devices = [('ap', ap.ap_id)] + [('sta', sta.sta_id) for sta in active_stas
                                               if sta.connected_ap is ap]
                visit = arm['visits'].get(ap.ap_id, 0)
                key = devices[visit % len(devices)]
                arm['visits'][ap.ap_id] = visit + 1
                channel = scenario['sr_agents'][ap.ap_id]['mdp_class']
                action = arm['agents'][channel].select_action(arm['radio'].observation(key), explore=False)
                arm['thresholds'][key] = controller.actions.decode(action)
        arm['history'].append(arm['radio'].step(
            t, stas, aps, arm['thresholds'], initial_cca_dbm=controller.initial_cca_dbm))

    reference = evaluate_network_policies(
        scenario, training['qdb'], initial_nodes=(training['STAs'], training['APs']),
        duration=duration, seed=seed, progress=progress,
    )
    # Keep the restored evaluator entirely free of SR callbacks. Replay its
    # exact association decisions for SR diagnostics after primary measurement.
    # This cannot alter metric values, their demand stream, or policy actions.
    saved_numpy = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for method, common in reference.items():
                stas, aps = copy.deepcopy((training['STAs'], training['APs']))
                sta_map = {sta.sta_id: sta for sta in stas}
                ap_map = {ap.ap_id: ap for ap in aps}
                measured = dict(zip(common['evaluation_times'], common['history']))
                actions = {row['time']: row['cluster_actions'] for row in common['inference_history']}
                events = np.union1d(times, common['evaluation_times'])
                for t in tqdm(events, desc=f'{method} frozen SR diagnostics', disable=not progress):
                    for sta in stas:
                        if sta.connected_ap is not None and (
                                not sta.is_active(t) or not sta.connected_ap.is_active(t)):
                            sta.assign_to_ap(None, t)
                    if method == 'RAPSOVA':
                        for sta_id, ap_id in scenario['Free_STAs'].get(t, []):
                            sta_map[sta_id].assign_to_ap(None if ap_id is None else ap_map[ap_id], t)
                        for identifier, action in actions.get(t, {}).items():
                            template = scenario['subcontrollers_agents'][identifier]
                            matrix = matrix_representation(action, *template.MDP_class)
                            for i, sta_id in enumerate(template.controlled_stas):
                                ap_id = template.controlled_aps[int(matrix[i].argmax())]
                                sta_map[sta_id].assign_to_ap(ap_map[ap_id], t)
                    if t in measured:
                        row = measured[t]
                        for sta_id, ap_id in zip(row['sta_ids'], row['associations']):
                            sta_map[sta_id].assign_to_ap(None if ap_id is None else ap_map[ap_id], t)
                    observe(method, t, stas, aps)
    finally:
        np.random.set_state(saved_numpy)
    results = {}
    for method, label in [('Max-RSSI', 'Max-RSSI + fixed CCA'), ('RAPSOVA', 'RAPSOVA + federated SR')]:
        common, arm = reference[method], arms[method]
        delivered = [row['mean_throughput_mbps'] for row in arm['history']]
        results[label] = {
            **common,
            'metric_definition': 'rapsova_load_shared_shannon_and_cluster_jain',
            # Retain joint-notebook aliases while exposing the complete common
            # evaluator output, including identical per-instant measurements.
            'evaluation_start': common['evaluation_start_time'],
            'evaluation_end': common['evaluation_end_time'],
            'mean_throughput_mbps': common['window_mean_throughput_mbps'],
            'frozen_rapsova_agents': common['frozen_agents'],
            'frozen_sr_agents': arm['agents'],
            'sr_radio_history': arm['history'],
            'mean_delivered_throughput_mbps': float(np.mean(delivered)) if delivered else float('nan'),
        }
    return results

"""Fixed-membership cluster experiments using the shared physical models."""

from numbers import Integral, Real
from collections.abc import Mapping
import copy
import random
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from architectures import architecture_classes, make_q_network, normalize_architecture
from cluster_environment import Cluster_Environment
from mobility import field_from_params, regions_from_params
from nodes import AP, STA
from python_radio import configure_python_radio
from rl_common import resolve_device
from response_timing import class_response_time, regular_grid_times, snap_to_event
from utils import uniform_AP_placement


def _duration_seconds(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < 0):
        raise ValueError('evaluation_duration must be nonnegative and finite')
    return float(value)


def fixed_mobile_cluster(params, num_interactions, num_stas=3, num_aps=3, *, beta=.1,
                         evaluation_duration=0., scenario_duration=None):
    """Generate N training transitions and an optional inference period in seconds.

    The cluster keeps the same STAs and APs active throughout. As in the original
    toy, exactly num_aps locations are drawn uniformly; the full deployment's
    random AP count and membership changes are deliberately outside this test.
    Each STA gets its own sampled rectangle. Movement uses the shared field and
    STA walk. Exact mobility events are independent of policy decisions.
    beta configures the environment reward for both training and evaluation.
    The first N+1 returned instants are separated by time_step + num_aps**num_stas/4000.
    With evaluation_duration > 0, append the common time_step measurement grid
    from T = times[N] through T + evaluation_duration, including the endpoint.
    Generate the full trajectory once so policy actions cannot affect mobility.
    num_interactions=0 creates an evaluation-only network starting at time zero.
    scenario_duration optionally sets the full physical coverage independently
    of the training/evaluation clocks and must cover their complete interval.
    """
    if (isinstance(num_interactions, bool) or not isinstance(num_interactions, Integral)
            or num_interactions < 0):
        raise ValueError('num_interactions must be a nonnegative integer')
    for name, value in [('num_stas', num_stas), ('num_aps', num_aps)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    evaluation_duration = _duration_seconds(evaluation_duration)
    dt = params['time_step']
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('time_step must be positive and finite')
    response_time = class_response_time(params, num_stas, num_aps)
    times = np.arange(num_interactions + 1, dtype=float) * response_time
    training_end = float(times[-1])
    evaluation_end = training_end + evaluation_duration
    if not np.isfinite(evaluation_end) or (evaluation_duration > 0 and evaluation_end <= training_end):
        raise ValueError('evaluation_duration must produce a finite later endpoint')
    physical_end = evaluation_end if scenario_duration is None else _duration_seconds(scenario_duration)
    if physical_end < evaluation_end:
        raise ValueError('scenario_duration must cover training plus the full evaluation window')
    if evaluation_duration:
        measurements = training_end + np.asarray(regular_grid_times(0., evaluation_duration, dt))
        times = np.r_[times, measurements[1:], evaluation_end]
    width, height = params['area_sides']
    area = (0, width, 0, height)
    regions = regions_from_params(params)
    field = field_from_params(params)
    positions = uniform_AP_placement(num_aps, area)
    frequencies = list(params['channel_freqs'].values())
    aps = [AP(i, position, [[0., np.inf]], np.random.choice(frequencies),
              **params['ap_base_params']) for i, position in enumerate(positions)]
    configure_python_radio(aps, params)
    for ap in aps:
        ap.cluster_membership_history[0] = 0
    stas = [STA(i, 0., np.inf, regions.sample(), params['sta_base_params']['data_rates'], dt,
                max_tx_power=params['sta_base_params'].get('max_tx_power', 20),
                trajectory_horizon=0, alpha_6=params['alpha_6'], mobility_field=field)
            for i in range(num_stas)]
    # Advance all STAs chronologically so extending the duration preserves the
    # sampled training trajectories and does not depend on policy frequencies.
    t = 0.
    while t < physical_end:
        t = min(min(sta.next_mobility_time for sta in stas), physical_end)
        for sta in stas:
            sta.ensure_position_at(t)
    # Generate once before learning: exploration/replay draws cannot alter motion.
    environment = Cluster_Environment(stas, aps, beta=beta)
    if params.get('reward_mode') == 'shannon_demand_load_v1':
        environment.reward_mode = params['reward_mode']
    environment.time_step = float(dt)
    environment.response_time = response_time
    environment.scenario_duration = physical_end
    return environment, times


def compare_architectures(environment, decision_times, num_episodes, steps_per_episode=100,
                          architectures=('DQA', 'DQN', 'AQL'), seed=42, verbose=False,
                          *, agent_options=None, progress=True, device='cpu', include_max_rssi=False,
                          evaluation_duration=0.):
    """Train until T, then infer with frozen models on the shared continuation.

    The first num_episodes*steps_per_episode transitions are used for training.
    T is decision_times[training_steps]. With evaluation_duration > 0, apply
    model decisions every environment.response_time in [T, T + evaluation_duration).
    Associations are held between decisions. Throughput and fairness are sampled
    on a common environment.time_step grid, also used by max-RSSI. The timeline
    must cover the full period. Legacy environments without timing metadata
    continue to use their supplied evaluation instants.
    A zero duration retains the single-snapshot mode at T for existing callers.
    Physical and demand draws match, and each architecture starts from the same RNG seeds.
    Sampling, exploration, and replay streams can diverge across algorithms.
    Environment.step retains its per-call demand sampling; AQL draws candidates
    with PyTorch, separately from NumPy's demand draws. Evaluation disables
    epsilon exploration and learning, while AQL retains sampled maximization.

    agent_options optionally maps architecture names to agent constructor kwargs.
    The helper controls env, initial_parameters, and epsilon_start; all models
    begin with epsilon=1. Options for valid, unselected architectures are allowed.
    progress shows training and inference bars with counts and ETA for each architecture.
    Set progress=False to silence the bars.
    device selects 'cpu', 'cuda', 'cuda:N', or 'auto' (CUDA if available).
    A model-specific agent_options[name]['device'] overrides the common device.
    Neural computations run there; the physical simulator and replay storage stay
    on CPU. Timings synchronize CUDA at phase boundaries to include queued work.

    Evaluation records every action, reward and load-shared per-STA throughput
    (selected link's Shannon capacity divided by its AP's associated STA count).
    The throughput series averages across STAs separately at each instant, using
    Real_code's metric with correct link indexing. window_mean_throughput_mbps
    averages these spatial means equally across all common measurement instants,
    and window_sta_throughputs_mbps averages each STA's throughput on that grid.
    No duration weighting is applied. Existing snapshot fields, including
    mean_throughput_mbps, retain the last measurement's values. No replay insertion,
    optimizer step, target update or epsilon decay occurs during inference.

    AP demand fairness uses shared raw required rates at each measurement instant,
    summed per AP under the current association. Jain's index includes all APs,
    including idle APs, and is recorded at every measurement. mean_jain_index is the
    arithmetic mean across these instants, with no duration weighting. All-zero
    AP demands use index 1 by convention. Measurement draws no extra demands.

    include_max_rssi adds a nonlearning 'Max-RSSI' baseline on the time_step grid.
    It reuses the environment's standard per-AP RSSI selector,
    with separate radio randomness to preserve the common demand draws. Its
    agent is None, episode_rewards is empty, and training time/parameter count
    are zero. The baseline always runs on CPU.
    """
    if not isinstance(include_max_rssi, bool):
        raise ValueError('include_max_rssi must be a boolean')
    evaluation_duration = _duration_seconds(evaluation_duration)
    for value in (num_episodes, steps_per_episode):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError('Episode and step counts must be positive integers')
    names = [normalize_architecture(name) for name in architectures]
    if not names or len(set(names)) != len(names):
        raise ValueError('Choose at least one architecture, without duplicates')
    if agent_options is None:
        agent_options = {}
    if not isinstance(agent_options, Mapping):
        raise ValueError('agent_options must map architecture names to keyword mappings')
    options_by_name = {}
    for name, options in agent_options.items():
        name = normalize_architecture(name)
        if name in options_by_name:
            raise ValueError('agent_options must not repeat an architecture')
        if not isinstance(options, Mapping) or any(not isinstance(key, str) for key in options):
            raise ValueError('Each architecture needs a mapping of keyword options')
        reserved = {'env', 'initial_parameters', 'epsilon_start'}.intersection(options)
        if reserved:
            raise ValueError(f'agent_options cannot override helper-controlled values: {sorted(reserved)}')
        options_by_name[name] = dict(options)
    devices = {name: resolve_device(options_by_name.get(name, {}).get('device', device))
               for name in names}
    training_steps = num_episodes * steps_per_episode
    times = np.asarray(decision_times, dtype=float)
    if (times.ndim != 1 or len(times) < training_steps + 1 or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError('decision_times must include N+1 increasing times for N training transitions')
    training_end = float(times[training_steps])
    evaluation_end = training_end + evaluation_duration
    if not np.isfinite(evaluation_end) or (evaluation_duration > 0 and evaluation_end <= training_end):
        raise ValueError('evaluation_duration must produce a finite later endpoint')
    if times[-1] < evaluation_end:
        raise ValueError('decision_times must cover T + evaluation_duration; extend the scenario first')
    evaluation_times = (times[training_steps:][times[training_steps:] < evaluation_end]
                        if evaluation_duration else np.array([training_end]))
    response_times = None
    if evaluation_duration and hasattr(environment, 'response_time'):
        evaluation_times = training_end + np.asarray(regular_grid_times(
            0., evaluation_duration, environment.time_step))
        response_times = training_end + np.asarray(regular_grid_times(
            0., evaluation_duration, environment.response_time))
    results = {}
    for name in names:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env = copy.deepcopy(environment)
        _, agent_class, _ = architecture_classes(name)
        model = make_q_network(env.num_stas, env.num_aps, name)
        options = dict(options_by_name.get(name, {}))
        options['device'] = devices[name]
        agent = agent_class(env, initial_parameters=model.get_parameters(), epsilon_start=1.,
                            **options)
        if agent.device.type == 'cuda':
            torch.cuda.synchronize(agent.device)
        started = time.perf_counter()
        rewards = agent.train(num_episodes, steps_per_episode,
                              decision_times=times[:training_steps + 1], verbose=verbose,
                              progress=progress)
        if agent.device.type == 'cuda':
            torch.cuda.synchronize(agent.device)
        training_seconds = time.perf_counter() - started

        agent.policy_net.eval()
        evaluation = _evaluate_policy(
            env, evaluation_times,
            lambda state, t: agent.select_action(state, exploration=False),
            seed=seed + 1, device=agent.device, end_time=evaluation_end, name=name, progress=progress,
            response_times=response_times,
        )
        results[name] = {
            **evaluation,
            'agent': agent, 'environment': env,
            'episode_rewards': np.asarray(rewards),
            'training_seconds': training_seconds,
            'device': str(agent.device),
            'parameter_count': sum(p.numel() for p in agent.policy_net.parameters()),
        }
    if include_max_rssi:
        results['Max-RSSI'] = evaluate_max_rssi(
            environment, evaluation_times, seed=seed, end_time=evaluation_end, progress=progress,
        )
    return results


def _evaluate_policy(env, times, select_action, *, seed, device, end_time, name, progress,
                     response_times=None):
    """Infer on the response clock and measure held actions on the common grid."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    actions, rewards, throughputs = [], [], []
    required_rates, ap_demands = [], []
    asynchronous = response_times is not None
    decision_instants = np.asarray(times if response_times is None else response_times)
    if asynchronous:
        decision_instants = np.asarray([snap_to_event(t, times) for t in decision_instants])
    response_set = set(decision_instants)
    measurement_set = set(times)
    event_times = np.union1d(times, decision_instants)
    measurement_rng = np.random.RandomState(seed)
    observation_rng = np.random.RandomState(seed + 101)
    reward_rng = np.random.RandomState(seed + 202)
    inferred_times, inferred_actions = [], []

    def sampled_state(t, rng):
        state = np.random.get_state()
        try:
            np.random.set_state(rng.get_state())
            observation = env._get_state(t)
            rng.set_state(np.random.get_state())
        finally:
            np.random.set_state(state)
        return observation

    def sampled_reward(t):
        state = np.random.get_state()
        try:
            np.random.set_state(reward_rng.get_state())
            reward = env._get_reward(t)
            reward_rng.set_state(np.random.get_state())
        finally:
            np.random.set_state(state)
        return reward

    with torch.no_grad(), tqdm(event_times, desc=f'{name} inference', unit='event',
                              disable=not progress or len(event_times) == 1,
                              dynamic_ncols=True) as instants:
        for t in instants:
            if asynchronous:
                state = sampled_state(t, measurement_rng if t in measurement_set else observation_rng)
                if t in response_set:
                    action = select_action(state, t)
                    env.set_action(action, t)
                    inferred_times.append(t)
                    inferred_actions.append(action)
                if t not in measurement_set:
                    continue
                rewards.append(sampled_reward(t))
            else:
                # Retain the standalone snapshot and legacy timeline behavior.
                state = env._get_state(t)
                action = select_action(state, t)
                rewards.append(env.step(action, t))
                inferred_times.append(t)
                inferred_actions.append(action)
            actions.append(action)
            throughputs.append(env.get_theoretical_throughputs(t))
            # Use the common sample's raw demands (also the policy observation
            # when a response is due). Include zero-load AP columns.
            start = env.num_stas * env.num_aps
            rates = state[start:start + env.num_stas].copy()
            required_rates.append(rates)
            ap_demands.append(env.connection_matrix.T @ rates)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    sta_throughputs = np.asarray(throughputs)
    mean_throughputs = sta_throughputs.mean(axis=1)
    ap_demands = np.asarray(ap_demands)
    denominator = env.num_aps * np.square(ap_demands).sum(axis=1)
    # Jain's formula is undefined at all-zero demand; treat that as balanced.
    jain_indices = np.divide(np.square(ap_demands.sum(axis=1)), denominator,
                             out=np.ones(len(times)), where=denominator > 0)
    return {
        'evaluation_start_time': float(times[0]),
        'evaluation_end_time': float(end_time),
        'evaluation_times': np.asarray(times).copy(),
        'evaluation_rewards': np.asarray(rewards),
        'evaluation_actions': np.asarray(actions, dtype=np.int64),
        'inference_decision_times': np.asarray(inferred_times, dtype=float),
        'inference_actions': np.asarray(inferred_actions, dtype=np.int64),
        'evaluation_sta_throughputs_mbps': sta_throughputs,
        'evaluation_mean_throughputs_mbps': mean_throughputs,
        'window_sta_throughputs_mbps': sta_throughputs.mean(axis=0),
        'window_mean_throughput_mbps': float(mean_throughputs.mean()),
        'evaluation_required_rates_mbps': np.asarray(required_rates),
        'evaluation_ap_demands_mbps': ap_demands,
        'evaluation_jain_indices': jain_indices,
        'mean_jain_index': float(jain_indices.mean()),
        # Preserve scalar fields as the final common sample's measurements.
        'evaluation_time': float(times[-1]),
        'evaluation_reward': float(rewards[-1]),
        'evaluation_action': int(actions[-1]),
        'sta_throughputs_mbps': sta_throughputs[-1].copy(),
        'mean_throughput_mbps': float(mean_throughputs[-1]),
        'jain_index': float(jain_indices[-1]),
        'evaluation_seconds': elapsed,
    }


def evaluate_max_rssi(environment, evaluation_time, *, seed=42, end_time=None, progress=False):
    """Apply max-RSSI on a copy at one instant or an increasing array of instants.

    Use the same seed as compare_architectures to match its demand draws.
    Radio selection reuses get_max_rssi_association_matrix (first AP wins ties).
    Its per-AP path loss/shadowing draws have an independent RNG stream; reward
    and load-shared throughput use the same evaluator as the agents. end_time
    specifies when the final association stops being held (default: last instant).
    """
    raw_times = np.asarray(evaluation_time)
    if raw_times.dtype.kind not in 'iuf':
        raise ValueError('evaluation_time must contain nonnegative finite instants')
    times = np.atleast_1d(raw_times.astype(float))
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError('evaluation_time must contain increasing nonnegative finite instants')
    end_time = float(times[-1]) if end_time is None else _duration_seconds(end_time)
    if end_time < times[-1]:
        raise ValueError('end_time cannot precede the last decision')
    env = copy.deepcopy(environment)
    radio_rng = np.random.RandomState(seed + 2)

    def select_action(state, t):
        # AP.calculate_rssi uses NumPy's global RNG even with zero shadowing.
        # Isolate those draws so they cannot change subsequent demand samples.
        demand_rng_state = np.random.get_state()
        try:
            np.random.set_state(radio_rng.get_state())
            association = env.get_max_rssi_association_matrix(t)
            radio_rng.set_state(np.random.get_state())
        finally:
            np.random.set_state(demand_rng_state)
        # Same least-significant-STA-first encoding as matrix_representation.
        return sum(int(ap) * env.num_aps ** i
                   for i, ap in enumerate(association.argmax(axis=1)))

    evaluation = _evaluate_policy(env, times, select_action,
                                 seed=seed + 1, device=torch.device('cpu'),
                                 end_time=end_time, name='Max-RSSI', progress=progress,
                                 response_times=(times if len(times) > 1 and
                                                 hasattr(environment, 'response_time') else None))
    return {
        **evaluation,
        'agent': None, 'environment': env, 'episode_rewards': np.array([], dtype=float),
        'training_seconds': 0., 'device': 'cpu', 'parameter_count': 0,
    }

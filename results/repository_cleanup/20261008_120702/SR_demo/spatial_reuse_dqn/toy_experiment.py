"""Isolated spatial-reuse InstL/EpL training and frozen-policy comparisons.

This module trains local spatial-reuse agents and compares their frozen
policies on a common physical scenario, with optional model federation.
"""

import copy
from collections.abc import Mapping
from dataclasses import replace
from numbers import Integral, Real
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from .agent import EpisodicDQNAgent, InstantDQNAgent
from .actions import DiscreteActionSpace
from .config import DQNConfig
from .experience import Transition
from .federation import average_local_models, initialize_common_model
from .fairness import jain_throughput_index
from .toy_environment import SpatialReuseEnvironment, sinr_to_rate_mbps


DEFAULT_CCA_THRESHOLDS_DBM = (-82., -72., -62., -52., -42.)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def training_slot_budget(episodes, control_slots, history_length, num_stas):
    """Safe physical-trace bound: warm-up plus at most S+1 windows per sweep."""
    episodes = _positive_int(episodes, 'episodes')
    control_slots = _positive_int(control_slots, 'control_slots')
    history_length = _positive_int(history_length, 'history_length')
    num_stas = _positive_int(num_stas, 'num_stas')
    return history_length + episodes * (num_stas + 1) * control_slots


def _action_space(values):
    thresholds = np.asarray(values, dtype=float)
    if (thresholds.ndim != 1 or not len(thresholds)
            or not np.isfinite(thresholds).all()
            # or np.any(thresholds < -82) 
            or np.any(thresholds > -10)
            or len(np.unique(thresholds)) != len(thresholds)):
        raise ValueError('CCA choices must be distinct finite thresholds in the paper range [-82, -10] dBm')
    return DiscreteActionSpace(thresholds.tolist())


def _selected_devices(environment, queues, offset):
    """Visit each cell's snapshot once, skipping STAs that have since handed over."""
    return [(ap, queue[offset]) for ap, queue in enumerate(queues)
            if offset < len(queue) and environment.owner(queue[offset]) == ap]


def train_instant_learning(scenario, **options):
    """Train with immediate per-device updates; see train_spatial_reuse for options."""
    return train_spatial_reuse(scenario, learning_pattern='InstL', **options)


def train_episodic_learning(scenario, **options):
    """Train with one replay update per device sweep (paper Algorithm 1)."""
    return train_spatial_reuse(scenario, learning_pattern='EpL', **options)


def train_spatial_reuse(scenario, *, learning_pattern='InstL', episodes=200, control_slots=100,
                           initial_cca_dbm=-82., cca_thresholds_dbm=DEFAULT_CCA_THRESHOLDS_DBM,
                           history_length=100, downlink_fraction=.5, agent_config=None,
                           device='cpu', seed=42, progress=True,
                           probe_start_slot=None, probe_interval=20, probe_duration=10.,
                           federation_interval_slots=None, common_initial_model=None):
    """Train one independent AP agent with the selected learning cadence.

    Each reporting episode is one sweep over each AP and its current STAs. APs
    operate concurrently: each selects one device's CCA, the physical network
    advances control_slots slots, then each AP observes that SAME device's mean
    throughput and new interference history. InstL updates after every device;
    EpL stores all device transitions and makes one minibatch update after the
    full sweep. Epsilon decays per transition in InstL and per sweep in EpL,
    including replay warm-up. Target copies count actual optimizer updates for
    both variants. Other devices retain their most recent threshold.
    Associations refresh by max-RSSI every base slot; a handed-over STA is skipped
    in its old cell's sweep and joins its new cell's next sweep. The AP agent is
    persistent across handovers. Sweep boundaries are not terminal transitions.

    Paper defaults have 100 history/evaluation slots. Raw rewards are Eq. (11)
    mean delivered Mbps, summed by AP within a sweep for the learning curves.
    Replay receives reward divided by the maximum PHY rate, a fixed positive
    scale for numerical conditioning. Raw, normalized and running-sum rewards
    are all retained. Initial history is collected using fixed CCA, not training.

    agent_config may also be one DQNConfig per AP, allowing exploration decay
    to account for different numbers of device visits. Native InstL/EpL decay
    clocks are unchanged. Its architecture selects DQN or state-action DQA;
    action_values is bound to the actual ordered CCA grid used in this run.
    Optional probes measure frozen greedy policies before
    learning, every probe_interval sweeps and at the end, on one reserved future
    window. Each probe resets queues/history at probe_start_slot, warms history
    with fixed CCA, then reuses the regular frozen-policy evaluator. Probes never
    enter replay or advance training. Reserve these slots beyond the worst-case
    training budget (and beyond the final evaluation window in the notebook).

    federation_interval_slots=Q enables synchronous equal-weight averaging of all
    AP online models every Q PHYSICAL slots after the history warm-up. Broadcasts
    synchronize online and target networks; replay, Adam state, epsilon and update
    counters stay local. Communication consumes no physical slots. Control windows
    are split at exact federation boundaries without adding decisions or shortening
    reward measurements. If an aggregation coincides with a local update/sweep end,
    complete those local updates first, then aggregate before the next decision.
    Applied CCA values persist until their next scheduled decision.

    common_initial_model defaults to True with federation, False otherwise. Set it
    to True for every arm of a federation comparison, including no federation, to
    use identical initial neuron coordinates (AP 0's model) across all clients.
    The initial broadcast is not counted as a periodic aggregation round.
    """
    if learning_pattern not in ('InstL', 'EpL'):
        raise ValueError("learning_pattern must be 'InstL' or 'EpL'")
    episodes = _positive_int(episodes, 'episodes')
    control_slots = _positive_int(control_slots, 'control_slots')
    history_length = _positive_int(history_length, 'history_length')
    if federation_interval_slots is not None:
        federation_interval_slots = _positive_int(federation_interval_slots, 'federation_interval_slots')
    if common_initial_model is None:
        common_initial_model = federation_interval_slots is not None
    if not isinstance(common_initial_model, bool):
        raise ValueError('common_initial_model must be a boolean or None')
    if scenario.num_slots < training_slot_budget(episodes, control_slots, history_length, scenario.num_stas):
        raise ValueError('Scenario is too short for the worst-case training sweep budget; generate a longer trace')
    actions = _action_space(cca_thresholds_dbm)
    env = SpatialReuseEnvironment(scenario, initial_cca_dbm=initial_cca_dbm,
                                  history_length=history_length, downlink_fraction=downlink_fraction)
    config = DQNConfig() if agent_config is None else agent_config
    configs = ([config] * scenario.num_aps if isinstance(config, DQNConfig)
               else list(config) if isinstance(config, (list, tuple)) else [])
    if len(configs) != scenario.num_aps or not all(isinstance(c, DQNConfig) for c in configs):
        raise ValueError('agent_config must be a DQNConfig or one DQNConfig per AP')
    if probe_start_slot is not None:
        probe_start_slot = _positive_int(probe_start_slot, 'probe_start_slot')
        probe_interval = _positive_int(probe_interval, 'probe_interval')
        if (isinstance(probe_duration, bool) or not isinstance(probe_duration, Real)
                or not np.isfinite(probe_duration) or probe_duration <= 0):
            raise ValueError('probe_duration must be positive and finite')
        probe_slots = int(round(probe_duration / scenario.time_step))
        if probe_slots < 1 or not np.isclose(probe_slots * scenario.time_step, probe_duration):
            raise ValueError('probe_duration must be a whole number of time_step slots')
        budget = training_slot_budget(episodes, control_slots, history_length, scenario.num_stas)
        if probe_start_slot < budget:
            raise ValueError('Probe window must lie beyond the worst-case training budget')
        if probe_start_slot + history_length + probe_slots > scenario.num_slots:
            raise ValueError('Scenario is too short for the reserved probe window')
    agent_class = InstantDQNAgent if learning_pattern == 'InstL' else EpisodicDQNAgent
    agents = [agent_class(replace(configs[ap], observation_dim=history_length,
                                     action_count=len(actions), action_values=tuple(actions.values),
                                     seed=int(seed) + ap), device=device)
              for ap in range(scenario.num_aps)]
    if common_initial_model:
        initialize_common_model(agents)
    # Validate compatibility for explicitly independently initialized federation
    # without changing its weights; the common initialization already validates.
    if federation_interval_slots is not None and not common_initial_model:
        from .federation import _compatible_states
        _compatible_states(agents)
    reward_scale = float(sinr_to_rate_mbps(100., scenario.bandwidth_mhz))
    episode_rewards = np.zeros((episodes, scenario.num_aps))
    episode_decisions = np.zeros_like(episode_rewards, dtype=int)
    episode_losses = np.full_like(episode_rewards, np.nan)
    episode_epsilons = np.zeros_like(episode_rewards)
    episode_updates = np.zeros_like(episode_decisions)
    episode_end_times, records, probes = [], [], []
    started = time.perf_counter()
    probe_seconds = 0.
    federation_events = []
    next_federation_slot = (None if federation_interval_slots is None
                            else history_length + federation_interval_slots)

    def federate_if_due():
        nonlocal next_federation_slot
        if next_federation_slot is None or env.cursor < next_federation_slot:
            return
        if env.cursor != next_federation_slot:
            raise RuntimeError('A physical federation boundary was skipped')
        details = average_local_models(agents)
        federation_events.append({
            'round': len(federation_events) + 1, 'slot': env.cursor,
            'training_slot': env.cursor - history_length,
            'time': env.cursor * scenario.time_step,
            'update_counts': tuple(agent.update_count for agent in agents),
            'transition_counts': tuple(agent.transition_count for agent in agents),
            **details,
        })
        next_federation_slot += federation_interval_slots

    def advance_control_window():
        if next_federation_slot is None:
            return env.advance(control_slots)['device_throughputs_mbps']
        end = env.cursor + control_slots
        chunks = []
        while env.cursor < end:
            following = min(end, next_federation_slot)
            chunks.append(env.advance(following - env.cursor)['device_throughputs_mbps'])
            # A boundary at the reward-window end is deferred until all local
            # updates at that instant are complete. Interior boundaries are exact.
            if env.cursor < end:
                federate_if_due()
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def probe(completed_sweeps):
        nonlocal probe_seconds
        if probe_start_slot is None:
            return
        probe_started = time.perf_counter()
        neutral = SpatialReuseEnvironment(scenario, initial_cca_dbm=initial_cca_dbm,
                                           history_length=history_length,
                                           downlink_fraction=downlink_fraction)
        # A deliberately reset diagnostic window, not a continuation of queues
        # from training. All checkpoints see exactly this same initial state.
        neutral.cursor = probe_start_slot
        neutral.advance(history_length)
        snapshot = dict(scenario=scenario, agents=agents, environment=neutral,
                        learning_pattern=learning_pattern, training_end_slot=neutral.cursor,
                        control_slots=control_slots, history_length=history_length,
                        downlink_fraction=downlink_fraction, cca_thresholds_dbm=actions.values)
        comparison = evaluate_sr_policies(snapshot, duration=probe_duration,
                                          fixed_cca_dbm=initial_cca_dbm, progress=False)
        row = {'completed_sweeps': completed_sweeps}
        for name, result in comparison.items():
            rates = result['device_throughputs_mbps']
            cell_rates = rates[:, :scenario.num_aps].copy()
            for ap in range(scenario.num_aps):
                cell_rates[:, ap] += (rates[:, scenario.num_aps:]
                                      * (result['associations'] == ap)).sum(axis=1)
            key = 'policy' if name == learning_pattern else 'fixed_cca'
            row[key + '_cell_throughputs_mbps'] = cell_rates.mean(axis=0)
            row[key + '_network_throughput_mbps'] = result['window_network_throughput_mbps']
        probes.append(row)
        probe_seconds += time.perf_counter() - probe_started

    probe(0)
    env.advance(history_length)
    federation_label = '' if federation_interval_slots is None else f' Q={federation_interval_slots}'
    with tqdm(range(episodes), desc=f'SR {learning_pattern}{federation_label} training', unit='sweep',
              disable=not progress, dynamic_ncols=True) as bar:
        for episode in bar:
            queues = [env.devices_for_ap(ap) for ap in range(scenario.num_aps)]
            losses = [[] for _ in agents]
            previous_updates = [agent.update_count for agent in agents]
            for offset in range(max(map(len, queues))):
                selected = _selected_devices(env, queues, offset)
                if not selected:
                    continue
                federate_if_due()
                before = {}
                start_slot = env.cursor
                for ap, transmitter in selected:
                    state = env.observation(transmitter)
                    action = agents[ap].select_action(state, explore=True)
                    env.thresholds_dbm[transmitter] = actions.decode(action)
                    before[ap] = (transmitter, state, action)
                device_throughputs = advance_control_window()
                for ap, (transmitter, state, action) in before.items():
                    next_state = env.observation(transmitter)
                    reward = float(device_throughputs[:, transmitter].mean())
                    update = agents[ap].observe(Transition(
                        state, action, reward / reward_scale, next_state, terminated=False))
                    episode_rewards[episode, ap] += reward
                    episode_decisions[episode, ap] += 1
                    if update.loss is not None:
                        losses[ap].append(update.loss)
                    records.append({
                        'episode': episode, 'ap': ap, 'device': transmitter,
                        'start_slot': start_slot, 'end_slot': env.cursor,
                        'action': action, 'cca_dbm': actions.decode(action),
                        'reward_mbps': reward, 'normalized_reward': reward / reward_scale,
                        'state': state.copy(), 'next_state': next_state.copy(),
                    })
            if learning_pattern == 'EpL':
                for ap, agent in enumerate(agents):
                    update = agent.end_episode()
                    if update.loss is not None:
                        losses[ap].append(update.loss)
            federate_if_due()
            for ap, values in enumerate(losses):
                if values:
                    episode_losses[episode, ap] = np.mean(values)
                episode_epsilons[episode, ap] = agents[ap].epsilon
                episode_updates[episode, ap] = agents[ap].update_count - previous_updates[ap]
            episode_end_times.append(env.cursor * scenario.time_step)
            if probe_start_slot is not None and ((episode + 1) % probe_interval == 0 or episode + 1 == episodes):
                probe(episode + 1)
            bar.set_postfix(time_s=f'{episode_end_times[-1]:.1f}',
                            mean_reward=f'{episode_rewards[episode].mean():.2f}', refresh=False)
    if agents[0].device.type == 'cuda':
        torch.cuda.synchronize(agents[0].device)
    total_seconds = time.perf_counter() - started
    return {
        'scenario': scenario, 'agents': agents, 'environment': env,
        'learning_pattern': learning_pattern,
        'federation_interval_slots': federation_interval_slots,
        'common_initial_model': common_initial_model, 'federation_events': federation_events,
        'cca_thresholds_dbm': actions.values, 'control_slots': control_slots,
        'history_length': history_length, 'downlink_fraction': downlink_fraction,
        'reward_scale_mbps': reward_scale,
        'episode_rewards': episode_rewards,
        'mean_decision_rewards': np.divide(episode_rewards, episode_decisions,
                                          out=np.full_like(episode_rewards, np.nan),
                                          where=episode_decisions > 0),
        'cumulative_rewards': np.cumsum(episode_rewards, axis=0),
        'checkpoint_probes': probes, 'probe_start_slot': probe_start_slot,
        'episode_decisions': episode_decisions, 'episode_losses': episode_losses,
        'episode_epsilons': episode_epsilons, 'episode_updates': episode_updates,
        'episode_end_times': np.asarray(episode_end_times), 'transition_records': records,
        'training_end_slot': env.cursor, 'training_end_time': env.cursor * scenario.time_step,
        'training_seconds': total_seconds - probe_seconds,
        'probe_seconds': probe_seconds, 'total_seconds': total_seconds,
    }


def evaluate_sr_policies(training_result, *, duration=10., fixed_cca_dbm=-82., progress=True,
                         baseline_label='Fixed CCA'):
    """Compare frozen learned variants and fixed CCA on identical future slots.

    Accept a single training result or a mapping of display labels to results,
    e.g. {'InstL (no federation)': result, 'InstL (Q=100)': result2}. A single
    result preserves its training-cutoff queues/history. For a comparison of
    variants, both must use the same scenario, cutoff and physical protocol.
    A neutral fixed-CCA replay of slots [0, T) supplies common initial queues and
    histories for ALL methods, rather than favoring one learner's training state.
    This replay does not train any agent. The scenario is shared read-only;
    mutable environment state and the trained agents are copied.
    At T, every transmitter's CCA is initialized from its current AP's greedy
    frozen policy, then the same device-sweep schedule continues without observe.
    The baseline holds one CCA at all APs/STAs. Throughput is delivered UL+DL bits
    per second, sampled every time_step, never the training reward or a best slot.
    Every policy, including the fixed-CCA baseline, uses max-RSSI association.
    No optimization or federation occurs during evaluation. baseline_label sets
    the baseline's display/key name and must differ from every learned-policy label.
    """
    if not isinstance(training_result, Mapping) or not training_result:
        raise ValueError('Supply a training result or a nonempty mapping of variants')
    multi_variant = 'scenario' not in training_result
    trained = (dict(training_result) if multi_variant else
               {training_result.get('learning_pattern', 'InstL'): training_result})
    if any(not isinstance(name, str) or not name.strip() for name in trained):
        raise ValueError('Learned-policy labels must be nonempty strings')
    if (not isinstance(baseline_label, str) or not baseline_label.strip()
            or baseline_label in trained):
        raise ValueError('baseline_label must be a nonempty string distinct from learned-policy labels')
    reference = next(iter(trained.values()))
    scenario = reference['scenario']
    start_slot = reference['training_end_slot']
    for name, result in trained.items():
        pattern = result.get('learning_pattern', 'InstL')
        if pattern not in ('InstL', 'EpL'):
            raise ValueError('Unrecognized training learning_pattern')
        if name in ('InstL', 'EpL') and pattern != name:
            raise ValueError('Variant name does not match its training learning_pattern')
        if result['scenario'] is not scenario:
            raise ValueError('Compared variants must share the same scenario object')
        if result['training_end_slot'] != start_slot or result['environment'].cursor != start_slot:
            raise ValueError('Compared variants must have the same training cutoff and environment cursor')
        if (any(result[key] != reference[key] for key in (
                'control_slots', 'history_length', 'downlink_fraction'))
                or tuple(result['cca_thresholds_dbm']) != tuple(reference['cca_thresholds_dbm'])):
            raise ValueError('Compared variants must use matching control, history, traffic and CCA settings')
    if (isinstance(duration, bool) or not isinstance(duration, Real)
            or not np.isfinite(duration) or duration <= 0):
        raise ValueError('duration must be positive and finite')
    slots = int(round(duration / scenario.time_step))
    if slots < 1 or not np.isclose(slots * scenario.time_step, duration, rtol=1e-10, atol=1e-12):
        raise ValueError('duration must be a whole number of time_step slots')
    if start_slot + slots > scenario.num_slots:
        raise ValueError('Scenario must cover the full frozen evaluation window')
    if not np.isfinite(fixed_cca_dbm) or not -82 <= fixed_cca_dbm <= -10:
        raise ValueError('fixed_cca_dbm must lie in [-82, -10]')
    actions = _action_space(reference['cca_thresholds_dbm'])
    initial_environment = reference['environment']
    if multi_variant:
        initial_environment = SpatialReuseEnvironment(
            scenario, initial_cca_dbm=fixed_cca_dbm, history_length=reference['history_length'],
            downlink_fraction=reference['downlink_fraction'])
        with tqdm(total=start_slot, desc='SR common fixed-CCA initial state', unit='slot',
                  disable=not progress, dynamic_ncols=True) as bar:
            while initial_environment.cursor < start_slot:
                count = min(4096, start_slot - initial_environment.cursor)
                initial_environment.advance(count)
                bar.update(count)
    results = {}
    for method in (*trained, baseline_label):
        # A copied environment must not duplicate the potentially large common trace.
        env = copy.deepcopy(initial_environment, memo={id(scenario): scenario})
        agents = copy.deepcopy(trained[method]['agents']) if method in trained else []
        for agent in agents:
            agent.online_network.eval()
            agent.online_network.requires_grad_(False)
            agent.target_network.eval()
            agent.target_network.requires_grad_(False)
        decisions = []
        if agents:
            for transmitter in range(scenario.num_devices):
                ap = env.owner(transmitter)
                action = agents[ap].select_action(env.observation(transmitter), explore=False)
                env.thresholds_dbm[transmitter] = actions.decode(action)
                decisions.append((start_slot, ap, transmitter, action))
        else:
            env.thresholds_dbm[:] = fixed_cca_dbm
        blocks, cca_history = [], []
        queues, offset = [], 0
        started = time.perf_counter()
        with torch.no_grad(), tqdm(total=slots, desc=f'{method} frozen SR evaluation',
                                  unit='slot', disable=not progress, dynamic_ncols=True) as bar:
            while env.cursor < start_slot + slots:
                if agents:
                    if not queues or offset == max(map(len, queues)):
                        queues = [env.devices_for_ap(ap) for ap in range(scenario.num_aps)]
                        offset = 0
                    # At T all devices were already assigned a greedy threshold.
                    if env.cursor != start_slot:
                        for ap, transmitter in _selected_devices(env, queues, offset):
                            action = agents[ap].select_action(env.observation(transmitter), explore=False)
                            env.thresholds_dbm[transmitter] = actions.decode(action)
                            decisions.append((env.cursor, ap, transmitter, action))
                    offset += 1
                count = min(reference['control_slots'], start_slot + slots - env.cursor)
                cca_history.append(np.repeat(env.thresholds_dbm[None, :], count, axis=0))
                blocks.append(env.advance(count))
                bar.update(count)
        if agents and agents[0].device.type == 'cuda':
            torch.cuda.synchronize(agents[0].device)
        sta_rates = np.concatenate([block['sta_throughputs_mbps'] for block in blocks])
        network_rates = sta_rates.sum(axis=1)
        results[method] = {
            'evaluation_times': np.arange(start_slot, start_slot + slots) * scenario.time_step,
            'evaluation_start_time': start_slot * scenario.time_step,
            'evaluation_end_time': (start_slot + slots) * scenario.time_step,
            'sta_throughputs_mbps': sta_rates,
            'device_throughputs_mbps': np.concatenate([block['device_throughputs_mbps'] for block in blocks]),
            'network_throughputs_mbps': network_rates,
            'mean_sta_throughputs_mbps': sta_rates.mean(axis=1),
            'window_mean_throughput_mbps': float(sta_rates.mean()),
            'window_network_throughput_mbps': float(network_rates.mean()),
            'window_sta_throughputs_mbps': sta_rates.mean(axis=0),
            'sta_throughput_jain_index': jain_throughput_index(sta_rates.mean(axis=0)),
            'required_rates_mbps': scenario.demands_mbps[start_slot:start_slot + slots].copy(),
            'associations': scenario.associations[start_slot:start_slot + slots].copy(),
            'cca_history_dbm': np.concatenate(cca_history),
            'active_transmitters': np.concatenate([block['active_transmitters'] for block in blocks]),
            'decisions': decisions, 'agents': agents, 'environment': env,
            'initial_queued_bits': initial_environment.queued_bits.copy(),
            'initial_histories': initial_environment.histories.copy(),
            'initial_state_source': ('fixed_cca_continuation' if multi_variant else 'training_continuation'),
            'evaluation_seconds': time.perf_counter() - started,
        }
    return results

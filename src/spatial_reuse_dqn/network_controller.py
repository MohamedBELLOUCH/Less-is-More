"""Instant-learning AP clients and threshold-gated FedAvg models per channel."""

from dataclasses import replace
from numbers import Integral

import numpy as np

from .agent import InstantDQNAgent
from .config import DQNConfig
from .experience import Transition
from .federation import average_local_models, _broadcast
from .network_environment import NetworkSREnvironment
from .scheduling import SRThresholdSchedule, SR_SCHEDULE_VERSION
from .slot_environment import sinr_to_rate_mbps
from .actions import cca_action_space as _action_space, DEFAULT_CCA_THRESHOLDS_DBM
from .participation import sr_participation_enabled


class ChannelSRController:
    """One rotating-device CCA decision per active AP per SR slot.

    Each AP shares its local InstL network with its associated STAs. Thresholds
    advance once per channel aggregation round. Every Q absolute slots, active clients
    with optimizer updates since their last download may upload. Zero admits
    every eligible model; positive thresholds require improvement in mean raw
    device reward over the last channel score. Accepted online models average
    equally and broadcast to active clients' online/target networks. Replay,
    optimizer state, exploration and counters remain local. Reactivated clients
    download their channel's latest global model before their next decision.
    """

    def __init__(self, scenario, sequences, maxima=None, *, agent_config=None,
                 cca_thresholds_dbm=DEFAULT_CCA_THRESHOLDS_DBM, initial_cca_dbm=-82.,
                 history_length=10, downlink_fraction=.5, seed=42, device='cpu',
                 progress=True, training_channels=None, enabled=True):
        if scenario.get('sr_schedule_version') != SR_SCHEDULE_VERSION:
            raise ValueError('Regenerate the scenario with sr_enabled=True')
        self.scenario = scenario
        self.params = scenario['simulation_params']
        self.enabled = bool(enabled) and sr_participation_enabled(scenario)
        channels = tuple(self.params['channel_freqs'] if training_channels is None else training_channels)
        self.channels = channels
        if not channels or not set(channels).issubset(self.params['channel_freqs']):
            raise ValueError('SR training channels must be a nonempty subset of the physical channels')
        if any(metadata['mdp_class'] not in channels for metadata in scenario['sr_agents'].values()):
            raise ValueError('Every SR client must belong to a selected training channel')
        schedule_params = dict(self.params, channel_freqs={ch: self.params['channel_freqs'][ch] for ch in channels})
        self.schedule = SRThresholdSchedule(schedule_params, sequences, maxima)
        self.dt = float(self.params['sr_time_step'])
        self.Q = self.params['sr_upload_frequency']
        if isinstance(self.Q, bool) or not isinstance(self.Q, Integral) or self.Q < 1:
            raise ValueError('sr_upload_frequency must be a positive integer')
        self.actions = _action_space(cca_thresholds_dbm)
        self.initial_cca_dbm = float(initial_cca_dbm)
        if not np.isfinite(self.initial_cca_dbm):
            raise ValueError('initial_cca_dbm must be finite')
        config = DQNConfig(architecture='DQA', hidden_sizes=(20, 20)) if agent_config is None else agent_config
        self.config = replace(config, observation_dim=history_length,
                              action_count=len(self.actions), action_values=tuple(self.actions.values))
        self.environment = NetworkSREnvironment(self.params, history_length=history_length,
                                                downlink_fraction=downlink_fraction, seed=seed)
        self.global_models = {
            channel: InstantDQNAgent(replace(self.config, seed=seed + i), device=device)
            for i, channel in enumerate(channels) if self.enabled}
        self.global_scores = dict.fromkeys(self.global_models, 0.)
        self.agents = {}
        for i, (ap_id, metadata) in enumerate(sorted(scenario['sr_agents'].items()) if self.enabled else []):
            agent = InstantDQNAgent(replace(self.config, seed=seed + 100 + i), device=device)
            _broadcast([agent], self.global_models[metadata['mdp_class']].online_network.state_dict())
            self.agents[ap_id] = agent
        self.thresholds, self.latest_upload_thresholds = {}, {}
        self.visits = dict.fromkeys(self.agents, 0)
        self.last_broadcast_updates = dict.fromkeys(self.agents, 0)
        self.reward_sums = dict.fromkeys(self.agents, 0.)
        self.reward_counts = dict.fromkeys(self.agents, 0)
        self.previous_active = set()
        self.pending = []
        self.history, self.reward_history, self.federation_events = [], [], []
        self.last_finished_slot = -1
        self.end_time = float('inf')
        self.threshold_callback = None
        self.reward_scale = float(sinr_to_rate_mbps(100., self.params['ap_base_params']['bandwidth']))

    def _channel(self, ap_id):
        return self.scenario['sr_agents'][ap_id]['mdp_class']

    def _download(self, ap_id):
        state = self.global_models[self._channel(ap_id)].online_network.state_dict()
        _broadcast([self.agents[ap_id]], state)
        self.last_broadcast_updates[ap_id] = self.agents[ap_id].update_count
        self.reward_sums[ap_id], self.reward_counts[ap_id] = 0., 0

    def finish_slot(self, boundary, aps):
        """Commit completed transitions before the next SR decisions."""
        if not self.pending:
            return
        slot, transitions = self.pending
        if boundary + 1e-12 < (slot + 1) * self.dt:
            return
        for ap_id, key, state, action, reward in transitions:
            self.agents[ap_id].observe(Transition(
                state, action, reward / self.reward_scale,
                self.environment.observation(key), terminated=False))
            self.reward_sums[ap_id] += reward
            self.reward_counts[ap_id] += 1
            self.reward_history.append({'time': (slot + 1) * self.dt, 'ap_id': ap_id,
                                        'channel': self._channel(ap_id), 'reward_mbps': reward})
        self.pending = []
        self.last_finished_slot = slot
        if (slot + 1) % self.Q == 0:
            active = {ap.ap_id for ap in aps if ap.is_active(boundary)}
            self._federate(slot + 1, active)

    def _federate(self, slot, active):
        for channel, global_agent in self.global_models.items():
            threshold = self.schedule.next_threshold(channel)
            candidates = [ap_id for ap_id in sorted(active)
                          if self._channel(ap_id) == channel and ap_id in self.previous_active
                          and self.agents[ap_id].update_count > self.last_broadcast_updates[ap_id]
                          and self.reward_counts[ap_id] > 0]
            if self.threshold_callback is not None:
                threshold = float(self.threshold_callback(channel, slot * self.dt, candidates))
            scores = {ap_id: self.reward_sums[ap_id] / self.reward_counts[ap_id] for ap_id in candidates}
            thresholds = dict.fromkeys(candidates, threshold)
            self.latest_upload_thresholds.update(thresholds)
            accepted = [ap_id for ap_id in candidates if thresholds[ap_id] == 0.
                        or scores[ap_id] - self.global_scores[channel] > thresholds[ap_id]]
            old_score = self.global_scores[channel]
            if accepted:
                average_local_models([self.agents[ap_id] for ap_id in accepted])
                _broadcast([global_agent], self.agents[accepted[0]].online_network.state_dict())
                self.global_scores[channel] = float(np.mean([scores[ap_id] for ap_id in accepted]))
                for ap_id in sorted(active):
                    if self._channel(ap_id) == channel:
                        self._download(ap_id)
            self.federation_events.append({
                'slot': slot, 'time': slot * self.dt, 'channel': channel,
                'round': self.schedule.event_counts[channel], 'threshold': threshold,
                'candidates': tuple(candidates), 'accepted': tuple(accepted),
                'thresholds': thresholds, 'local_scores': scores,
                'previous_global_score': old_score, 'global_score': self.global_scores[channel],
            })

    def __call__(self, t, stas, aps):
        if not self.enabled:
            if t not in self.scenario['sr_decision_times_dict'] or t + self.dt > self.end_time + 1e-12:
                return
            fixed = self.params.get('fixed_cca_dbm', self.initial_cca_dbm)
            for node in [*stas, *aps]:
                node.CCA_threshold = fixed
            self.history.append(self.environment.step(t, stas, aps, {}, initial_cca_dbm=fixed))
            return
        self.finish_slot(t, aps)
        assignments = self.scenario['sr_decision_times_dict']
        if t not in assignments or t + self.dt > self.end_time + 1e-12:
            return
        active = set(assignments[t])
        node_by_key = {('ap', ap.ap_id): ap for ap in aps}
        node_by_key.update({('sta', sta.sta_id): sta for sta in stas})
        for key, node in node_by_key.items():
            node.CCA_threshold = self.thresholds.get(key, self.initial_cca_dbm)
        selected = []
        for ap_id in sorted(active):
            if ap_id not in self.previous_active:
                self._download(ap_id)
            devices = [('ap', ap_id)] + [('sta', sta.sta_id) for sta in stas
                                        if sta.is_active(t) and sta.connected_ap is not None
                                        and sta.connected_ap.ap_id == ap_id]
            key = devices[self.visits[ap_id] % len(devices)]
            self.visits[ap_id] += 1
            state = self.environment.observation(key)
            action = self.agents[ap_id].select_action(state, explore=True)
            self.thresholds[key] = self.actions.decode(action)
            node_by_key[key].CCA_threshold = self.thresholds[key]
            selected.append((ap_id, key, state, action))
        self.previous_active = active
        row = self.environment.step(t, stas, aps, self.thresholds, initial_cca_dbm=self.initial_cca_dbm)
        self.history.append(row)
        self.pending = [int(round(t / self.dt)), [
            (*item, row['device_rates_mbps'][item[1]]) for item in selected]]

    def snapshot(self):
        """Portable copies of committed channel models, excluding local weights."""
        return {channel: {key: tensor.detach().cpu().clone()
                          for key, tensor in agent.online_network.state_dict().items()}
                for channel, agent in self.global_models.items()}

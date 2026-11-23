"""Experiment 2 SR clients on the shared Python or packet radio clock."""
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import replace
from numbers import Integral
from types import SimpleNamespace

import numpy as np

from spatial_reuse_dqn.agent import InstantDQNAgent
from spatial_reuse_dqn.config import DQNConfig
from spatial_reuse_dqn.federation import _broadcast
from spatial_reuse_dqn.network_controller import ChannelSRController
from rl_common import resolve_device
from .paper_metrics import class_paper_metrics
from spatial_reuse_dqn.participation import sr_participation_enabled


def apply_fixed_background(thresholds, stas, aps, participants, fixed_cca_dbm, previous_fixed):
    """Reset nonparticipating BSSs, including STAs that hand over out of SR control."""
    controlled = {('ap', ap.ap_id) for ap in aps if ap.ap_id in participants}
    controlled.update(('sta', sta.sta_id) for sta in stas
                      if sta.connected_ap is not None and sta.connected_ap.ap_id in participants)
    all_keys = {('ap', ap.ap_id) for ap in aps} | {('sta', sta.sta_id) for sta in stas}
    for key in previous_fixed & controlled:
        thresholds.pop(key, None)
    fixed = all_keys - controlled
    thresholds.update(dict.fromkeys(fixed, fixed_cca_dbm))
    return fixed


class PacketRadioHistory:
    """Same normalized interference-history inputs as the Python SR adapter.

Interference is sampled at control boundaries from transmitting foreign BSSs;
per-device reward is payload delivered during the completed slot, attributed to
the transmitter. This is not a replay of an analytical delivery estimate.
"""
    def __init__(self, history_length, dt):
        self.history_length, self.dt = history_length, dt
        self.histories = {}
        self.session = None
        self.initial_counters = None
        self.row = None

    def keys(self):
        return ([('ap', i) for i in self.session.ap_ids]
                + [('sta', i) for i in self.session.sta_ids])

    def observation(self, key):
        return self.histories.get(key, np.zeros(self.history_length, np.float32)).copy()

    def update_observations(self):
        for key, dbm in zip(self.keys(), self.session.snapshot['device_interference_dbm']):
            self.histories[key] = np.r_[self.observation(key)[1:],
                                        np.float32((np.clip(dbm, -110., -10.) + 110.) / 100.)]

    def step(self, t, stas, aps, thresholds, *, initial_cca_dbm=-82.):
        self.session.set_cca({key: thresholds.get(key, initial_cca_dbm) for key in self.keys()})
        self.initial_counters = np.asarray(self.session.snapshot['tx_delivered_bytes'], float)
        self.row = {'time': float(t), 'device_rates_mbps': dict.fromkeys(self.keys(),0.),
                    'link_interference_mw': {}}
        return self.row

    def complete_slot(self):
        counters = np.asarray(self.session.snapshot['tx_delivered_bytes'], float)
        rates = (counters - self.initial_counters) * 8 / (self.dt * 1e6)
        if np.any(rates < 0):
            raise RuntimeError('Packet counters moved backwards')
        self.row['device_rates_mbps'].update(zip(self.keys(), map(float, rates)))
        self.update_observations()


class CoexistenceSRController(ChannelSRController):
    """Reuse InstL, strict positive gate, zero-admits-all gate and channel FedAvg."""
    def __init__(self, scenario, threshold, *, enabled=True, options=None, seed=42):
        options = dict(options or {})
        record_reward_history = options.pop('record_reward_history', True)
        if not isinstance(record_reward_history, bool):
            raise ValueError('record_reward_history must be a boolean')
        enabled = bool(enabled) and sr_participation_enabled(scenario)
        options['device'] = resolve_device(options.get('device', 'cpu')) if enabled else 'cpu'
        self.episode_length = options.pop('episode_length', 100)
        if (isinstance(self.episode_length, bool) or not isinstance(self.episode_length, Integral)
                or self.episode_length < 1):
            raise ValueError('SR episode_length must be a positive integer')
        config = DQNConfig(**options.pop('agent_config', {'architecture':'DQA', 'hidden_sizes':(20,20)}))
        self.participation = scenario.get('sr_participation')
        if not enabled:
            options['initial_cca_dbm'] = scenario['simulation_params'].get('fixed_cca_dbm', -82.)
        channels = (self.participation['channels'] if self.participation is not None and 'channels' in self.participation
                    else [self.participation['channel']] if self.participation is not None
                    else scenario['simulation_params']['channel_freqs'])
        super().__init__(scenario, {ch:[threshold] for ch in channels},
                         {ch:threshold for ch in channels}, agent_config=config, seed=seed,
                         training_channels=channels, enabled=enabled, **options)
        self.enabled = enabled
        self.previous_fixed = set()
        # Keep the latest radio slot; optional raw rewards are separate from shared metrics.
        self.history = deque(maxlen=1)
        if not record_reward_history:
            self.reward_history = deque(maxlen=0)
        self.round_rewards = defaultdict(list)
        self.episode_rewards = defaultdict(list)
        self.paper_history = []
        self.fixed_pending = None
        self.completed_radio = None
        self.upload_callback = None
        if self.params.get('radio_backend') == 'ns3':
            self.environment = PacketRadioHistory(self.config.observation_dim, self.dt)

    def before_event(self, t, stas, aps, session=None):
        if session is not None:
            self.environment.session = session
        slot = self.pending[0] if self.pending else None
        due = slot is not None and t + 1e-12 >= (slot+1)*self.dt
        fixed_due = self.fixed_pending is not None and t + 1e-12 >= self.fixed_pending['time']+self.dt
        if due or fixed_due:
            if session is not None:
                self.environment.complete_slot()
            row = self.history[-1]
            self.completed_radio = row
            if due:
                transitions = self.pending[1]
                if session is not None:
                    transitions = [(*entry[:4], row['device_rates_mbps'][entry[1]]) for entry in transitions]
                    self.pending[1] = transitions
                for ap_id, _, _, _, reward in transitions:
                    self.episode_rewards[ap_id].append(float(reward))
                    if len(self.episode_rewards[ap_id]) == self.episode_length:
                        self.round_rewards[ap_id].append(sum(self.episode_rewards[ap_id]))
                        self.episode_rewards[ap_id] = []
                self.finish_slot(t, aps)
            self.fixed_pending = None
            if session is None:
                # Publish only completed-slot interference, before RAPSOVA observes.
                for sta in stas:
                    sta.python_interference_mw = deepcopy(row.get('link_interference_mw', {}).get(sta.sta_id, {}))

    def after_event(self, t, stas, aps, session=None):
        if session is not None:
            self.environment.session = session
        if self.enabled:
            self.configure_thresholds(stas, aps)
            # Native placeholders are replaced by completed counter deltas in before_event.
            super().__call__(t, stas, aps)
        elif t in self.scenario['sr_decision_times_dict'] and t+self.dt <= self.end_time+1e-12:
            row = self.environment.step(t, stas, aps, {}, initial_cca_dbm=self.initial_cca_dbm)
            self.history.append(row)
            self.fixed_pending = row

    def configure_thresholds(self, stas, aps):
        if self.participation is not None:
            self.previous_fixed = apply_fixed_background(
                self.thresholds, stas, aps, self.agents,
                self.participation['background_cca_dbm'], self.previous_fixed)
            for sta in stas:
                sta.CCA_threshold = self.thresholds.get(('sta', sta.sta_id), self.initial_cca_dbm)
            for ap in aps:
                ap.CCA_threshold = self.thresholds.get(('ap', ap.ap_id), self.initial_cca_dbm)

    def _federate(self, slot, active):
        active = set(active) & self.agents.keys()
        super()._federate(slot, active)
        for event in self.federation_events[-len(self.global_models):]:
            channel = event['channel']
            ids = [ap_id for ap_id in self.agents if self._channel(ap_id) == channel]
            if self.upload_callback is not None:
                self.upload_callback(channel, event['time'], [ap_id in event['accepted'] for ap_id in ids])
            for ap_id in ids:
                self.paper_history.append({
                    'MDP_class':(channel,), 'scheduled_upload_reached':True,
                    'scheduled_upload_time':event['time'], 'ap_id':ap_id,
                    'upload_gate_passed':ap_id in event['accepted'],
                    'metric_candidate':ap_id in event['candidates'],
                    'cumulative_rewards':np.asarray(self.round_rewards.pop(ap_id, []), float)})

    def paper_metrics(self, end):
        channel = self.channels[0]
        qdb = SimpleNamespace(QDB={(channel,):[[self.snapshot().get(channel, {}), 0.]]})
        return class_paper_metrics({'qdb':qdb, 'target_class':(channel,),
                                   'history':self.paper_history, 'training_end_time':end})


class FrozenPacketSR:
    """Committed channel policy only: no uploads, replay insertion or optimization."""
    def __init__(self, model, config, cca_values, dt=.01, *, ap_ids=None, fixed_cca_dbm=-82.):
        self.agent = InstantDQNAgent(replace(config, seed=0), device='cpu')
        _broadcast([self.agent], deepcopy(model))
        for network in (self.agent.online_network, self.agent.target_network):
            network.eval().requires_grad_(False)
        self.radio = PacketRadioHistory(config.observation_dim, dt)
        self.cca_values = tuple(cca_values)
        self.visits, self.thresholds, self.history = defaultdict(int), {}, []
        self.ap_ids = None if ap_ids is None else set(ap_ids)
        self.fixed_cca_dbm = fixed_cca_dbm
        self.previous_fixed = set()

    def step(self, t, session):
        self.radio.session = session
        if t > 0:
            self.radio.update_observations()
        actual = session.snapshot['actual_ap_ids']
        selected = []
        if self.ap_ids is not None:
            fixed = {('ap', a) for a in session.ap_ids if a not in self.ap_ids}
            fixed.update(('sta', s) for s, a in zip(session.sta_ids, actual) if a not in self.ap_ids)
            for key in self.previous_fixed - fixed:
                self.thresholds.pop(key, None)
            self.thresholds.update(dict.fromkeys(fixed, self.fixed_cca_dbm))
            self.previous_fixed = fixed
        for ap_id in session.ap_ids:
            if self.ap_ids is not None and ap_id not in self.ap_ids:
                continue
            devices = [('ap', ap_id)] + [('sta', s) for s,a in zip(session.sta_ids, actual) if a == ap_id]
            key = devices[self.visits[ap_id] % len(devices)]
            self.visits[ap_id] += 1
            action = self.agent.select_action(self.radio.observation(key), explore=False)
            self.thresholds[key] = self.cca_values[action]
            selected.append((key, action, self.thresholds[key]))
        session.set_cca(self.thresholds)
        self.history.append({'time':float(t), 'decisions':selected})

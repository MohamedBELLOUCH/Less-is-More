"""Streaming adapter for the existing SR radio/queue model on dynamic networks."""

import numpy as np

from .toy_environment import SRToyScenario, SpatialReuseEnvironment
from python_radio import radio_config_from_params, path_loss_db, noise_power_dbm


class NetworkSREnvironment:
    """Reuse the SR slot kernel with live associations and orthogonal channels.

    Queues and interference histories follow STA identities across handovers.
    Unassociated active STAs accumulate offered traffic; departed queues are
    discarded. Exogenous draws depend on slot and seed, not learned policies.
    """

    def __init__(self, params, *, history_length=10, downlink_fraction=.5, seed=42):
        if not 0 <= downlink_fraction <= 1:
            raise ValueError('downlink_fraction must lie in [0, 1]')
        self.params = params
        self.dt = float(params['sr_time_step'])
        self.history_length = history_length
        self.downlink_fraction = downlink_fraction
        self.seed = int(seed)
        self.queues, self.histories = {}, {}

    def observation(self, key):
        return self.histories.get(key, np.zeros(self.history_length, dtype=np.float32)).copy()

    def demands(self, t, stas):
        slot = int(round(t / self.dt))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, slot, 0]))
        return {sta.sta_id: float(rng.choice(sta.data_rates))
                for sta in sorted(stas, key=lambda sta: sta.sta_id) if sta.is_active(t)}

    def step(self, t, stas, aps, thresholds, *, initial_cca_dbm=-82.):
        aps = sorted((ap for ap in aps if ap.is_active(t)), key=lambda ap: ap.ap_id)
        stas = sorted((sta for sta in stas if sta.is_active(t)), key=lambda sta: sta.sta_id)
        ap_index = {ap.ap_id: i for i, ap in enumerate(aps)}
        linked = [sta for sta in stas if sta.connected_ap is not None
                  and sta.connected_ap.ap_id in ap_index]
        demands = self.demands(t, stas)
        self.queues = {key: value for key, value in self.queues.items() if key in demands}
        split = np.array([self.downlink_fraction, 1. - self.downlink_fraction])
        for sta in stas:
            self.queues.setdefault(sta.sta_id, np.zeros(2))
        linked_ids = {sta.sta_id for sta in linked}
        for sta in stas:
            if sta.sta_id not in linked_ids:
                self.queues[sta.sta_id] += demands[sta.sta_id] * 1e6 * self.dt * split
        device_rates = {('ap', ap.ap_id): 0. for ap in aps}
        device_rates.update({('sta', sta.sta_id): 0. for sta in stas})
        sta_rates = dict.fromkeys(demands, 0.)
        link_interference = {}
        keys = [('ap', ap.ap_id) for ap in aps] + [('sta', sta.sta_id) for sta in linked]
        for key in device_rates:
            if key not in keys or not linked:
                history = self.observation(key)
                self.histories[key] = np.r_[history[1:], np.float32(0.)]
        if linked:
            all_keys = [('ap', ap.ap_id) for ap in aps] + [('sta', sta.sta_id) for sta in stas]
            indices = [all_keys.index(key) for key in keys]
            slot = int(round(t / self.dt))
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, slot, 1]))
            priorities = rng.random(len(all_keys))[indices]
            receivers = rng.random(len(aps))
            xy = np.array([ap.position for ap in aps] + [sta.get_position(t) for sta in linked])
            owners = np.r_[np.arange(len(aps)), [ap_index[sta.connected_ap.ap_id] for sta in linked]]
            frequencies = np.array([ap.central_freq for ap in aps])[owners]
            distances = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
            loss = (20. * np.log10(4. * np.pi * frequencies[:, None] * 1e9 / 3e8)
                    + 20. * np.log10(np.maximum(distances, 1.)))
            shadowing = float(self.params['ap_base_params']['shadowing_loss'])
            if shadowing:
                draws = rng.normal(0., shadowing, (len(all_keys), len(all_keys)))
                lower = np.tril(draws, k=-1)
                loss += (lower + lower.T)[np.ix_(indices, indices)]
            powers = np.array([ap.tx_power for ap in aps] + [sta.max_tx_power for sta in linked])
            received = 10. ** ((powers[:, None] - loss) / 10.)
            received[frequencies[:, None] != frequencies[None, :]] = 0.
            np.fill_diagonal(received, 0.)
            radio = self.params['ap_base_params']
            noise = 10. ** ((radio['psd_noise'] + 10. * np.log10(radio['bandwidth'] * 1e6)) / 10.)
            # Explicitly opt in: the closed Experiment 1 and existing SR notebooks
            # retain their original slotted kernel unless coupling is requested.
            matched = radio_config_from_params(self.params) if self.params.get('coupled_radio') else None
            if matched is not None:
                received = 10. ** ((powers[:, None] - path_loss_db(distances, matched)) / 10.)
                received[frequencies[:, None] != frequencies[None, :]] = 0.
                np.fill_diagonal(received, 0.)
                noise = float(10 ** (noise_power_dbm(radio['bandwidth'], matched) / 10))
            frame = SRToyScenario(
                self.params, aps, linked, None, self.dt, radio['bandwidth'], noise,
                received[None], owners[len(aps):][None],
                np.array([[demands[sta.sta_id] for sta in linked]]),
                priorities[None], receivers[None],
            )
            env = SpatialReuseEnvironment(frame, history_length=self.history_length,
                                          downlink_fraction=self.downlink_fraction)
            env.queued_bits = np.stack([self.queues[sta.sta_id] for sta in linked], axis=1)
            env.histories = np.stack([self.observation(key) for key in keys])
            env.thresholds_dbm = np.array([thresholds.get(key, initial_cca_dbm) for key in keys])
            result = env.advance(1)
            if self.params.get('coupled_radio'):
                active = result['active_transmitters'][0]
                for i, sta in enumerate(linked):
                    receiver = len(aps) + i
                    # Candidate association excludes transmitters in that candidate BSS.
                    link_interference[sta.sta_id] = {
                        ap.ap_id: float((received[:, receiver] * active * (owners != j)).sum())
                        for j, ap in enumerate(aps)}
            for i, key in enumerate(keys):
                self.histories[key] = env.histories[i].copy()
                device_rates[key] = float(result['device_throughputs_mbps'][0, i])
            for i, sta in enumerate(linked):
                self.queues[sta.sta_id] = env.queued_bits[:, i].copy()
                sta_rates[sta.sta_id] = float(result['sta_throughputs_mbps'][0, i])
        return {'time': float(t), 'device_rates_mbps': device_rates,
                'link_interference_mw': link_interference,
                'sta_rates_mbps': sta_rates, 'required_rates_mbps': demands,
                'associations': {sta.sta_id: (sta.connected_ap.ap_id if sta.sta_id in linked_ids else None)
                                 for sta in stas},
                'network_throughput_mbps': float(sum(sta_rates.values())),
                'mean_throughput_mbps': float(np.mean(list(sta_rates.values()))) if stas else 0.}

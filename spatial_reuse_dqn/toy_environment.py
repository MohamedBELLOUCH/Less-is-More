"""Isolated spatial-reuse toy radio and fluid-traffic environment.

The received-power/SINR model follows Huang & Chin's log-distance model and
Table III PHY-rate thresholds. A randomized greedy access rule replaces packet
CSMA/CA: at most one transmitter per cell is admitted, and every admitted
transmitter must remain below its own CCA threshold after all admissions. This
priority resolution omits backoff, collisions, ACKs and protocol overhead.

Unlike the paper's saturated queues, the toy uses the project's required data
rates as offered traffic, split between uplink and downlink. Fluid queues retain
unserved bits and follow the STA during reassociation. PHY rates scale linearly
with bandwidth relative to the paper's 20 MHz table; this is a toy assumption.
None of the existing association, RAPSOVA radio or learning code is modified.
"""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from tqdm.auto import tqdm

from mobility import field_from_params, regions_from_params
from nodes import AP, STA


_SINR_THRESHOLDS_DB = np.array([2., 5., 9., 11., 15., 18., 20., 25., 29.])
_PHY_RATES_MBPS = np.array([7.2, 14.4, 21.7, 28.9, 43.3, 57.8, 65., 72.2, 86.7])
_HISTORY_FLOOR_DBM = -110.
_HISTORY_CEILING_DBM = -10.


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _real(value, name, *, positive=False, nonnegative=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or (positive and value <= 0)
            or (nonnegative and value < 0)):
        suffix = 'positive and finite' if positive else 'nonnegative and finite' if nonnegative else 'finite'
        raise ValueError(f'{name} must be {suffix}')
    return float(value)


def sinr_to_rate_mbps(sinr_db, bandwidth_mhz=20.):
    """Piecewise Table III rate, zero below 2 dB, scaled by bandwidth / 20."""
    bandwidth_mhz = _real(bandwidth_mhz, 'bandwidth_mhz', positive=True)
    values = np.asarray(sinr_db, dtype=float)
    if np.isnan(values).any():
        raise ValueError('sinr_db cannot contain NaN')
    indices = np.searchsorted(_SINR_THRESHOLDS_DB, values, side='right')
    rates = np.r_[0., _PHY_RATES_MBPS][indices] * (bandwidth_mhz / 20.)
    return float(rates) if values.ndim == 0 else rates


def admissible_transmitters(power_mw, owners, thresholds_dbm, candidates, priorities):
    """Return the mutually CCA-feasible greedy set as a boolean node mask.

    ``power_mw[transmitter, receiver]`` contains received power. ``owners`` maps
    every AP/STA to its current AP. Candidates is a boolean mask; lower random
    priority wins, with node index resolving exact ties. Powers from a candidate
    must satisfy both its own CCA and each previously admitted transmitter's CCA.
    """
    power = np.asarray(power_mw, dtype=float)
    if (power.ndim != 2 or power.shape[0] != power.shape[1]
            or not np.isfinite(power).all() or np.any(power < 0)):
        raise ValueError('power_mw must be a finite nonnegative square matrix')
    count = len(power)
    owners = np.asarray(owners)
    thresholds = np.asarray(thresholds_dbm, dtype=float)
    candidates = np.asarray(candidates)
    priorities = np.asarray(priorities, dtype=float)
    if (owners.shape != (count,) or not np.issubdtype(owners.dtype, np.integer)
            or np.any(owners < 0)):
        raise ValueError('owners must contain one nonnegative integer per node')
    if thresholds.shape != (count,) or not np.isfinite(thresholds).all():
        raise ValueError('thresholds_dbm must contain one finite value per node')
    if candidates.shape != (count,) or candidates.dtype != np.bool_:
        raise ValueError('candidates must be a boolean mask with one entry per node')
    if priorities.shape != (count,) or not np.isfinite(priorities).all():
        raise ValueError('priorities must contain one finite value per node')
    with np.errstate(over='ignore', under='ignore'):
        thresholds_mw = np.power(10., thresholds / 10.)
    return _admit(power, owners, thresholds_mw, candidates, priorities)


def _admit(power, owners, thresholds_mw, candidates, priorities):
    """Validated inner access loop, kept allocation-light for long traces."""
    active = np.zeros(len(owners), dtype=bool)
    sensed = np.zeros(len(owners), dtype=float)
    occupied = set()
    for transmitter in np.argsort(priorities, kind='stable'):
        if not candidates[transmitter] or int(owners[transmitter]) in occupied:
            continue
        if sensed[transmitter] >= thresholds_mw[transmitter]:
            continue
        if np.any(sensed[active] + power[transmitter, active] >= thresholds_mw[active]):
            continue
        active[transmitter] = True
        occupied.add(int(owners[transmitter]))
        sensed += power[transmitter] * (owners != owners[transmitter])
    return active


@dataclass
class SRToyScenario:
    """Reusable exogenous traces, with powers indexed [slot, TX, RX]."""

    params: dict
    aps: list
    stas: list
    mobility_field: object
    time_step: float
    bandwidth_mhz: float
    noise_mw: float
    received_power_mw: np.ndarray
    associations: np.ndarray
    demands_mbps: np.ndarray
    priorities: np.ndarray
    receiver_draws: np.ndarray

    @property
    def num_slots(self):
        return len(self.received_power_mw)

    @property
    def num_aps(self):
        return len(self.aps)

    @property
    def num_stas(self):
        return len(self.stas)

    @property
    def num_devices(self):
        return self.num_aps + self.num_stas

    @property
    def duration(self):
        return self.num_slots * self.time_step

    @property
    def times(self):
        return np.arange(self.num_slots, dtype=float) * self.time_step

    @property
    def device_labels(self):
        return tuple([f'AP {ap.ap_id}' for ap in self.aps]
                     + [f'STA {sta.sta_id}' for sta in self.stas])


def generate_sr_scenario(params, num_slots, *, num_aps=3, num_stas=5, seed=42,
                         ap_positions=None, progress=True):
    """Generate one common mobility, max-RSSI, traffic and access trace.

    All nodes remain active, all APs use channel 38, and mobility reuses the
    project's field/rectangle/STA model exactly. The default three APs form a
    triangle at area fractions (1/4,1/4), (3/4,1/4), (1/2,3/4); other AP counts
    use uniform positions unless explicit positions are supplied. No association
    balancing or placement rejection is performed. Source parameters and the
    caller's global NumPy random stream are preserved.

    params['area_sides'] bounds AP placement, the shared holding-time field and
    every complete STA rectangle. The shared grid walk keeps all positions in
    that rectangle for the whole trace. Rectangle dimensions keep their given
    distribution when the area changes; they are not scaled with the window.
    """
    num_slots = _integer(num_slots, 'num_slots')
    num_aps = _integer(num_aps, 'num_aps')
    num_stas = _integer(num_stas, 'num_stas')
    seed = _integer(seed, 'seed', 0)
    if seed >= 2**32:
        raise ValueError('seed must be less than 2**32')
    params = deepcopy(params)
    dt = _real(params['time_step'], 'time_step', positive=True)
    duration = _real(num_slots * dt, 'duration', positive=True)
    width, height = params['area_sides']
    width = _real(width, 'area width', positive=True)
    height = _real(height, 'area height', positive=True)
    frequency = _real(params['channel_freqs'][38], 'channel 38 frequency', positive=True)
    radio = params['ap_base_params']
    bandwidth = _real(radio['bandwidth'], 'bandwidth', positive=True)
    ap_power = _real(radio['tx_power'], 'AP tx_power')
    sta_power = _real(params['sta_base_params'].get('max_tx_power', 20.), 'STA max_tx_power')
    psd = _real(radio['psd_noise'], 'psd_noise')
    shadowing = _real(radio['shadowing_loss'], 'shadowing_loss', nonnegative=True)
    rate_values = np.asarray(params['sta_base_params']['data_rates'], dtype=float)
    if (rate_values.ndim != 1 or len(rate_values) == 0
            or not np.isfinite(rate_values).all() or np.any(rate_values < 0)):
        raise ValueError('data_rates must be a nonempty finite nonnegative sequence')
    noise_mw = float(10.**((psd + 10. * np.log10(bandwidth * 1e6)) / 10.))
    if not np.isfinite(noise_mw) or noise_mw <= 0:
        raise ValueError('radio parameters must give positive finite noise power')

    streams = np.random.SeedSequence(seed).spawn(5)
    placement_rng, radio_rng, demand_rng, priority_rng, receiver_rng = [
        np.random.default_rng(s) for s in streams]
    if ap_positions is None:
        ap_positions = (np.array([[.25, .25], [.75, .25], [.5, .75]]) * [width, height]
                        if num_aps == 3 else placement_rng.uniform([0., 0.], [width, height], (num_aps, 2)))
    positions = np.asarray(ap_positions, dtype=float)
    if (positions.shape != (num_aps, 2) or not np.isfinite(positions).all()
            or np.any(positions < 0) or np.any(positions > [width, height])):
        raise ValueError('ap_positions must contain one in-area (x, y) position per AP')

    # Shared constructors currently use NumPy's legacy stream. Keep their draws
    # local to this generation and advance jumps chronologically across STAs.
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        field = field_from_params(params)
        regions = regions_from_params(params)
        aps = [AP(i, position, [[0., np.inf]], frequency, **radio)
               for i, position in enumerate(positions)]
        for ap in aps:
            ap.cluster_membership_history[0] = 0
        stas = [STA(i, 0., np.inf, regions.sample(), rate_values.tolist(), dt,
                    max_tx_power=sta_power, trajectory_horizon=0,
                    alpha_6=params['alpha_6'], mobility_field=field)
                for i in range(num_stas)]
        with tqdm(total=duration, desc='SR mobility', unit='s', disable=not progress) as bar:
            current = 0.
            while current < duration:
                following = min(min(sta.next_mobility_time for sta in stas), duration)
                for sta in stas:
                    sta.ensure_position_at(following)
                bar.update(following - current)
                current = following
    finally:
        np.random.set_state(rng_state)

    count = num_aps + num_stas
    times = np.arange(num_slots, dtype=float) * dt
    coordinates = np.empty((num_slots, count, 2), dtype=float)
    coordinates[:, :num_aps] = positions
    for i, sta in enumerate(stas):
        jump_times = np.asarray(list(sta.trajectory))
        jump_positions = np.asarray(list(sta.trajectory.values()))
        coordinates[:, num_aps + i] = jump_positions[
            np.searchsorted(jump_times, times, side='right') - 1]
    received = np.empty((num_slots, count, count), dtype=float)
    tx_power = np.r_[np.full(num_aps, ap_power), np.full(num_stas, sta_power)]
    reference_loss = 20. * np.log10(4. * np.pi * frequency * 1e9 / 3e8)
    diagonals = np.arange(count)
    chunk_size = 4096
    for start in tqdm(range(0, num_slots, chunk_size), desc='SR radio traces',
                      unit='chunk', disable=not progress):
        end = min(start + chunk_size, num_slots)
        xy = coordinates[start:end]
        distances = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
        loss = reference_loss + 20. * np.log10(np.maximum(distances, 1.))
        if shadowing:
            # One reciprocal shadowing draw for each unordered physical link.
            draws = radio_rng.normal(0., shadowing, loss.shape)
            lower = np.tril(draws, k=-1)
            loss += lower + lower.transpose(0, 2, 1)
        with np.errstate(over='ignore', under='ignore'):
            powers = np.power(10., (tx_power[None, :, None] - loss) / 10.)
        powers[:, diagonals, diagonals] = 0.
        if not np.isfinite(powers).all():
            raise ValueError('radio parameters produce nonfinite received power')
        received[start:end] = powers
    associations = received[:, :num_aps, num_aps:].argmax(axis=1).astype(np.int64)
    demands = demand_rng.choice(rate_values, size=(num_slots, num_stas))
    priorities = priority_rng.random((num_slots, count))
    receiver_draws = receiver_rng.random((num_slots, num_aps))
    return SRToyScenario(params, aps, stas, field, dt, bandwidth, noise_mw,
                         received, associations, demands, priorities, receiver_draws)


class SpatialReuseEnvironment:
    """CCA-controlled fluid queues over one immutable exogenous scenario.

    Observation histories are one vector per device, sampled every physical
    slot from foreign-cell interference. dBm values are clipped to [-110, -10]
    and normalized as (dBm + 110) / 100. Initially every history entry is the
    -110 dBm floor (normalized zero). Histories and queues follow a STA when its
    max-RSSI AP changes; there is no reset at an AP sweep boundary.
    """

    def __init__(self, scenario, *, initial_cca_dbm=-82., history_length=100,
                 downlink_fraction=.5):
        self.scenario = scenario
        self.history_length = _integer(history_length, 'history_length')
        initial_cca_dbm = _real(initial_cca_dbm, 'initial_cca_dbm')
        self.downlink_fraction = _real(downlink_fraction, 'downlink_fraction')
        if not 0 <= self.downlink_fraction <= 1:
            raise ValueError('downlink_fraction must be between 0 and 1')
        self._validate_scenario()
        self.cursor = 0
        self.thresholds_dbm = np.full(scenario.num_devices, initial_cca_dbm, dtype=float)
        self.histories = np.zeros((scenario.num_devices, self.history_length), dtype=np.float32)
        self.queued_bits = np.zeros((2, scenario.num_stas), dtype=float)

    def _validate_scenario(self):
        scenario = self.scenario
        slots, aps, stas = scenario.num_slots, scenario.num_aps, scenario.num_stas
        for value, name in [(slots, 'num_slots'), (aps, 'num_aps'), (stas, 'num_stas')]:
            _integer(value, name)
        _real(scenario.time_step, 'time_step', positive=True)
        _real(scenario.bandwidth_mhz, 'bandwidth_mhz', positive=True)
        _real(scenario.noise_mw, 'noise_mw', positive=True)
        dimensions = {
            'received_power_mw': (slots, aps + stas, aps + stas),
            'associations': (slots, stas), 'demands_mbps': (slots, stas),
            'priorities': (slots, aps + stas), 'receiver_draws': (slots, aps),
        }
        for name, shape in dimensions.items():
            value = np.asarray(getattr(scenario, name))
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'{name} must be finite with shape {shape}')
        if (np.any(scenario.received_power_mw < 0) or np.any(scenario.demands_mbps < 0)):
            raise ValueError('received powers and demands must be nonnegative')
        if (not np.issubdtype(scenario.associations.dtype, np.integer)
                or np.any(scenario.associations < 0) or np.any(scenario.associations >= aps)):
            raise ValueError('associations must contain valid integer AP indices')
        if np.any(scenario.receiver_draws < 0) or np.any(scenario.receiver_draws >= 1):
            raise ValueError('receiver_draws must lie in [0, 1)')

    def observation(self, device):
        device = self._device_index(device)
        return self.histories[device].copy()

    def _device_index(self, device):
        device = _integer(device, 'device', 0)
        if device >= self.scenario.num_devices:
            raise ValueError('device is outside the scenario')
        return device

    def owner(self, device, slot=None):
        device = self._device_index(device)
        if slot is None:
            slot = min(self.cursor, self.scenario.num_slots - 1)
        slot = _integer(slot, 'slot', 0)
        if slot >= self.scenario.num_slots:
            raise ValueError('slot is outside the scenario')
        if device < self.scenario.num_aps:
            return device
        return int(self.scenario.associations[slot, device - self.scenario.num_aps])

    def devices_for_ap(self, apid):
        apid = _integer(apid, 'apid', 0)
        if apid >= self.scenario.num_aps:
            raise ValueError('apid is outside the scenario')
        slot = min(self.cursor, self.scenario.num_slots - 1)
        return [apid] + (self.scenario.num_aps
                        + np.flatnonzero(self.scenario.associations[slot] == apid)).tolist()

    def advance(self, num_slots):
        """Serve complete slots, returning throughputs and interference per slot.

        A zero-length block is valid and changes no state. An overrun is rejected
        before any queue/history/cursor changes. Throughput is actual delivered
        bits divided by slot duration, not offered load or unshared link capacity.
        """
        num_slots = _integer(num_slots, 'num_slots', 0)
        scenario = self.scenario
        if self.cursor + num_slots > scenario.num_slots:
            raise ValueError('advance would exceed the scenario duration')
        thresholds = np.asarray(self.thresholds_dbm, dtype=float)
        if thresholds.shape != (scenario.num_devices,) or not np.isfinite(thresholds).all():
            raise ValueError('thresholds_dbm must contain one finite value per device')
        with np.errstate(over='ignore', under='ignore'):
            threshold_mw = np.power(10., thresholds / 10.)
        aps, stas, devices = scenario.num_aps, scenario.num_stas, scenario.num_devices
        device_rates = np.zeros((num_slots, devices), dtype=float)
        sta_rates = np.zeros((num_slots, stas), dtype=float)
        transmitters = np.zeros((num_slots, devices), dtype=bool)
        interference_dbm = np.empty((num_slots, devices), dtype=float)
        start = self.cursor
        for offset in range(num_slots):
            slot = start + offset
            association = scenario.associations[slot]
            owners = np.r_[np.arange(aps), association]
            arrivals = scenario.demands_mbps[slot] * 1e6 * scenario.time_step
            self.queued_bits[0] += arrivals * self.downlink_fraction
            self.queued_bits[1] += arrivals * (1. - self.downlink_fraction)
            candidates = np.zeros(devices, dtype=bool)
            receivers = np.full(devices, -1, dtype=np.int64)
            receivers[aps:] = association
            candidates[aps:] = self.queued_bits[1] > 0.
            for apid in range(aps):
                backlogged = np.flatnonzero((association == apid) & (self.queued_bits[0] > 0.))
                if len(backlogged):
                    choice = int(scenario.receiver_draws[slot, apid] * len(backlogged))
                    receivers[apid] = aps + backlogged[choice]
                    candidates[apid] = True
            power = scenario.received_power_mw[slot]
            active = _admit(power, owners, threshold_mw, candidates, scenario.priorities[slot])
            transmitters[offset] = active
            foreign = owners[:, None] != owners[None, :]
            interference = (power * foreign * active[:, None]).sum(axis=0)
            observed_dbm = 10. * np.log10(np.maximum(interference, 10.**(_HISTORY_FLOOR_DBM / 10.)))
            interference_dbm[offset] = observed_dbm
            self.histories[:, :-1] = self.histories[:, 1:]
            self.histories[:, -1] = ((np.clip(observed_dbm, _HISTORY_FLOOR_DBM,
                                             _HISTORY_CEILING_DBM) - _HISTORY_FLOOR_DBM)
                                     / (_HISTORY_CEILING_DBM - _HISTORY_FLOOR_DBM))
            for transmitter in np.flatnonzero(active):
                receiver = receivers[transmitter]
                signal = power[transmitter, receiver]
                ratio = signal / (scenario.noise_mw + interference[receiver])
                sinr = 10. * np.log10(ratio) if ratio > 0 else -np.inf
                capacity = sinr_to_rate_mbps(sinr, scenario.bandwidth_mhz) * 1e6 * scenario.time_step
                direction, sta = ((0, receiver - aps) if transmitter < aps else (1, transmitter - aps))
                served = min(self.queued_bits[direction, sta], capacity)
                self.queued_bits[direction, sta] -= served
                throughput = served / (1e6 * scenario.time_step)
                device_rates[offset, transmitter] = throughput
                sta_rates[offset, sta] += throughput
        self.cursor += num_slots
        return {
            'device_throughputs_mbps': device_rates,
            'sta_throughputs_mbps': sta_rates,
            'network_throughputs_mbps': sta_rates.sum(axis=1),
            'mean_sta_throughputs_mbps': sta_rates.mean(axis=1),
            'active_transmitters': transmitters,
            'interference_dbm': interference_dbm,
            'associations': scenario.associations[start:self.cursor].copy(),
        }

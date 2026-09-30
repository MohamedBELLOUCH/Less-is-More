"""Channel classes and AP-slot schedules for joint RAPSOVA/SR scenarios."""

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from response_timing import regular_grid_times, snap_to_event, _time_step


SR_SCHEDULE_VERSION = 'channel_aggregation_rounds_v2'


def sr_aggregation_period(params):
    """Seconds between scheduled channel aggregation rounds (Q completed slots)."""
    q = params.get('sr_upload_frequency', 1000)
    if isinstance(q, bool) or not isinstance(q, Integral) or q < 1:
        raise ValueError('sr_upload_frequency must be a positive integer')
    return q * _time_step(params.get('sr_time_step', .01))


def completed_sr_rounds(t, params):
    """Count scheduled rounds, including empty/rejected rounds, never at t=0."""
    return int(np.floor((float(t) + 1e-12) / sr_aggregation_period(params)))


def validate_sr_parameters(params):
    """Validate the SR clock; channels do not need occurrence horizons."""
    channels = params.get('channel_freqs')
    if not isinstance(channels, Mapping) or not channels:
        raise ValueError('channel_freqs must specify the SR channel classes')
    sr_aggregation_period(params)
    return tuple(channels)


def validate_sr_horizons(params):
    """Compatibility validator: old horizons have no role in scenario generation."""
    return dict.fromkeys(validate_sr_parameters(params), 0)


def ap_channel(ap, params):
    matches = [ch for ch, freq in params['channel_freqs'].items()
               if np.isclose(ap.central_freq, freq, rtol=0., atol=1e-10)]
    if len(matches) != 1:
        raise ValueError(f'AP {ap.ap_id} must match exactly one configured channel')
    return matches[0]


def add_sr_schedule(scenario):
    """Insert complete SR slots, retaining RAPSOVA responses and partition times."""
    params = scenario['simulation_params']
    if not params.get('sr_enabled', False):
        return scenario
    channels = validate_sr_parameters(params)
    dt = float(params.get('sr_time_step', .01))
    original = scenario['decision_times_dict']
    events = sorted(original)
    end = float(scenario.get('stopping_time', events[-1]))
    slots = [snap_to_event(t, events) for t in regular_grid_times(0., end, dt)
             if t + dt <= end + 1e-12]
    metadata = {ap.ap_id: {'ap_id': ap.ap_id, 'mdp_class': ap_channel(ap, params)}
                for ap in scenario['APs']}
    assignments, ap_slot_counts = {}, dict.fromkeys(channels, 0)
    for t in slots:
        active = tuple(ap.ap_id for ap in scenario['APs'] if ap.is_active(t))
        assignments[t] = active
        for ap_id in active:
            ap_slot_counts[metadata[ap_id]['mdp_class']] += 1
    period = sr_aggregation_period(params)
    round_times = [snap_to_event(k * period, events)
                   for k in range(1, completed_sr_rounds(end, params) + 1)]
    counts = dict.fromkeys(channels, len(round_times))
    boundaries = {snap_to_event((round(t / dt) + 1) * dt, events) for t in slots}
    merged = dict(sorted({**{t: [] for t in set(slots) | boundaries | set(round_times)}, **original}.items()))
    indices = {t: i for i, t in enumerate(merged)}
    for ap in scenario['APs']:
        ap.cluster_membership_history = {
            indices[events[i]]: cluster for i, cluster in ap.cluster_membership_history.items()}
    scenario.update(decision_times_dict=merged, sr_decision_times_dict=assignments,
                    sr_agents=metadata, sr_time_step=dt, sr_schedule_version=SR_SCHEDULE_VERSION,
                    sr_mdp_observation_counts=counts,
                    sr_aggregation_round_times=round_times,
                    sr_ap_slot_observation_counts=ap_slot_counts)
    return scenario


class SRThresholdSchedule:
    """One threshold per channel aggregation round, shared by all candidates.

    Empty and rejected rounds also consume an entry. max_thresholds are finite
    fallback values used once the channel's round-indexed sequence is exhausted.
    """

    def __init__(self, params, sequences, maxima=None):
        channels = validate_sr_parameters(params)
        if not isinstance(sequences, Mapping) or set(sequences) != set(channels):
            raise ValueError('SR threshold sequences must specify every channel')
        maxima = {ch: 20. for ch in channels} if maxima is None else maxima
        if not isinstance(maxima, Mapping) or set(maxima) != set(channels):
            raise ValueError('SR maximum thresholds must specify every channel')
        self.sequences, self.maxima = {}, {}
        for ch in channels:
            values = np.asarray(sequences[ch])
            maximum = maxima[ch]
            if (values.ndim != 1 or values.dtype.kind not in 'iuf'
                    or not np.isfinite(values).all()):
                raise ValueError(f'SR thresholds for {ch} must be a one-dimensional sequence of finite real numbers')
            if (isinstance(maximum, (bool, np.bool_)) or not isinstance(maximum, Real)
                    or not np.isfinite(maximum)):
                raise ValueError(f'SR fallback threshold for {ch} must be a finite real number')
            self.sequences[ch] = tuple(float(v) for v in values)
            self.maxima[ch] = float(maximum)
        self.event_counts = dict.fromkeys(channels, 0)

    def next_threshold(self, channel):
        index = self.event_counts[channel]
        self.event_counts[channel] += 1
        values = self.sequences[channel]
        return values[index] if index < len(values) else self.maxima[channel]

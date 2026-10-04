"""Deterministic replay of existing scenario objects; no simulator handles saved."""
from copy import deepcopy
import os
from pathlib import Path
import pickle
import tempfile
import numpy as np

DEMAND_VERSION = 1


def save_scenario(scenario, path):
    """Replace a saved scenario atomically, keeping the previous file on errors."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            pickle.dump(scenario, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def ns_time(t):
    if not np.isfinite(t) or t < 0:
        raise ValueError('Simulation time must be finite and nonnegative')
    return int(round(float(t) * 1_000_000_000))


def prepare_scenario(scenario, seed):
    """Return a shallow scenario copy with a policy-independent offered-rate trace.

    The existing nodes, trajectories and scheduling fields keep their identities.
    Rates are sampled on the base grid and held between grid ticks. Each STA has
    its own RNG stream, unaffected by agent actions, call counts or other STAs.
    """
    params = scenario['simulation_params']
    dt = float(params['time_step'])
    duration = float(scenario['generated_duration'])
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError('Positive finite base time step and duration required')
    identity = (DEMAND_VERSION, int(seed), ns_time(dt), ns_time(duration),
                tuple((s.sta_id, tuple(s.data_rates)) for s in scenario['STAs']))
    previous = scenario.get('ns3_demand_history')
    if previous is not None and previous['identity'] == identity:
        return scenario
    count = int(np.ceil(duration / dt)) + 1
    rates = {}
    for sta in scenario['STAs']:
        choices = np.asarray(sta.data_rates, float)
        if not len(choices) or not np.isfinite(choices).all() or np.any(choices <= 0):
            raise ValueError('ns-3 demand choices must be finite positive Mbps')
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(sta.sta_id)]))
        rates[sta.sta_id] = rng.choice(choices, count)
    result = dict(scenario)
    result['ns3_demand_history'] = {'identity': identity, 'dt_ns': ns_time(dt), 'rates_mbps': rates}
    return result


def demands_at(scenario, sta_ids, t):
    history = scenario['ns3_demand_history']
    index = ns_time(t) // history['dt_ns']
    return np.array([history['rates_mbps'][i][index] for i in sta_ids], float)


def environment_scenario(environment, params, seed):
    history = getattr(environment, 'ns3_demand_history', None)
    if history is not None:
        seed = history['identity'][1]
    return prepare_scenario({'STAs': environment.stas, 'APs': environment.aps,
                             'ns3_demand_history': history,
                             'simulation_params': deepcopy(params),
                             'generated_duration': environment.scenario_duration}, seed)


def manifest_lines(scenario, seed):
    """Plain-text protocol: all exogenous events are sent before packet execution."""
    p = scenario['simulation_params']
    config = p['ns3']
    aps, stas = scenario['APs'], scenario['STAs']
    widths = {float(ap.bandwidth) for ap in aps}
    if len(widths) != 1 or next(iter(widths)) not in (20, 40, 80, 160):
        raise ValueError('Initial 5 GHz backend requires one supported common bandwidth')
    bandwidth = int(next(iter(widths)))
    channels = {round(float(f), 6): int(c) for c, f in p['channel_freqs'].items()}
    yield 'CONFIG 1 {} {} {} {} {} {} {} {} {} {} {}'.format(
        int(seed) % (2**32 - 1) + 1, bandwidth, config['cca_sensitivity_dbm'],
        config['cca_ed_dbm'], config['noise_figure_db'], config['packet_size_bytes'],
        config['downlink_fraction'], config['path_loss_exponent'],
        config['reference_loss_db'], config['measurement_max_age_s'], config['mcs'])
    for ap in aps:
        yield f'AP {ap.ap_id} {channels[round(float(ap.central_freq), 6)]} {ap.tx_power} {ap.position[0]} {ap.position[1]}'
    for sta in stas:
        xy = sta.get_position(sta.arrival_time)
        yield f'STA {sta.sta_id} {getattr(sta, "max_tx_power", 20)} {xy[0]} {xy[1]}'
    end = ns_time(scenario['generated_duration'])
    events = []
    for ap in aps:
        for start, stop in ap.activation_durations:
            if np.isfinite(start) and ns_time(max(0., start)) < end:
                events.append((ns_time(max(0., start)), f'ACTIVE AP {ap.ap_id} 1'))
            if np.isfinite(stop) and 0 <= stop <= scenario['generated_duration']:
                events.append((ns_time(stop), f'ACTIVE AP {ap.ap_id} 0'))
    history = scenario['ns3_demand_history']
    for sta in stas:
        birth = ns_time(sta.arrival_time)
        actual_death = (ns_time(sta.arrival_time + sta.sojourn_period)
                        if np.isfinite(sta.sojourn_period) else None)
        death = min(end, actual_death) if actual_death is not None else end
        if birth >= end:
            continue
        events.append((birth, f'ACTIVE STA {sta.sta_id} 1'))
        if actual_death is not None and actual_death <= end:
            events.append((actual_death, f'ACTIVE STA {sta.sta_id} 0'))
        # Current mobility stores absolute jump times, not interpolated waypoints.
        if getattr(sta, '_mobility', None) is None:
            raise ValueError('ns-3 replay currently requires the project GridMobility histories')
        for t, xy in sta.trajectory.items():
            timestamp = ns_time(t)
            if birth <= timestamp <= death:
                events.append((timestamp, f'MOVE {sta.sta_id} {xy[0]} {xy[1]}'))
        last = None
        for i, rate in enumerate(history['rates_mbps'][sta.sta_id]):
            timestamp = max(birth, i * history['dt_ns'])
            if i * history['dt_ns'] < birth and (i + 1) * history['dt_ns'] <= birth:
                continue
            if timestamp >= death:
                break
            if rate != last:
                events.append((timestamp, f'RATE {sta.sta_id} {rate}'))
                last = rate
    for timestamp, event in sorted(events):
        yield f'EVENT {timestamp} {event}'
    yield 'END'

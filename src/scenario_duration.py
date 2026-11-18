"""Physical scenario duration and optional time limits for training and prediction."""

import copy
from numbers import Real
import numpy as np


def validate_scenario_duration(params):
    value = params.get('simulation_time_horizon', 100.)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError('simulation_time_horizon must be a positive finite duration in seconds')
    return float(value)


def duration_parameters(params):
    """Normalize old configurations to 100 seconds unless a duration is supplied."""
    result = copy.deepcopy(params)
    result['simulation_time_horizon'] = validate_scenario_duration(params)
    for obsolete in ('mdp_horizons', 'sr_mdp_horizons', 'max_generation_steps'):
        result.pop(obsolete, None)
    return result


def resolve_simulation_duration(value, available):
    """None means the available scenario; a longer request stops at its end."""
    if value is None:
        value = available
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError('simulation_duration must be positive finite seconds or None')
    return min(float(value), float(available))


def scenario_duration(scenario):
    """The saved deployment duration, including for an already selected prefix."""
    for name in ('generated_duration', 'stopping_time'):
        if name in scenario:
            return float(scenario[name])
    if 'simulation_time_horizon' in scenario.get('simulation_params', {}):
        return float(scenario['simulation_params']['simulation_time_horizon'])
    return float(max(scenario['decision_times_dict']))


def simulation_prefix(scenario, simulation_duration=None):
    """Return a shallow time-prefix view; preserve nodes, parameters and event indices.

    Retain scheduled events at or before the deadline. No synthetic controller
    interaction, episode completion or upload is inserted at a cutoff.
    """
    if simulation_duration is None:
        return scenario
    full = scenario_duration(scenario)
    end = resolve_simulation_duration(simulation_duration, full)
    end = min(end, scenario.get('simulation_duration', full))
    if end >= full:
        return scenario
    result = dict(scenario, simulation_duration=end)
    result['decision_times_dict'] = {t: ids for t, ids in scenario['decision_times_dict'].items() if t <= end}
    if not result['decision_times_dict']:
        raise ValueError('simulation_duration ends before the first scenario event')
    if 'sr_decision_times_dict' in scenario:
        dt = scenario['simulation_params']['sr_time_step']
        result['sr_decision_times_dict'] = {t: ids for t, ids in scenario['sr_decision_times_dict'].items()
                                          if t + dt <= end + 1e-12}
    if 'sr_aggregation_round_times' in scenario:
        result['sr_aggregation_round_times'] = [t for t in scenario['sr_aggregation_round_times'] if t <= end]
    return result


def training_duration_metadata(scenario):
    full = scenario_duration(scenario)
    return {'simulation_duration': scenario.get('simulation_duration', full), 'scenario_duration': full}


def limit_decision_times(times, simulation_duration=None, *, available=None):
    """Cut a fixed-layout clock, keeping complete transitions and their observations."""
    values = np.asarray(times, dtype=float)
    if simulation_duration is None:
        return values
    end = resolve_simulation_duration(simulation_duration, values[-1] if available is None else available)
    values = values[values <= end]
    if not len(values):
        raise ValueError('simulation_duration ends before the first decision instant')
    return values

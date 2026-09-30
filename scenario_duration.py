"""Physical scenario duration, independent of class occurrences and training."""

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

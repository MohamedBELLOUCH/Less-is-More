"""SR participation and sampled-overhead conventions shared by all experiments."""
from numbers import Real

import numpy as np


def validate_ap_prop(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('AP_PROP must be a finite proportion in [0, 1]')
    return float(value)


def sr_participation_enabled(record):
    """Zero participation disables SR, including frozen global-policy inference."""
    params = record.get('simulation_params', record.get('simulation_parameters', {}))
    prop = record.get('sr_participation', {}).get('ap_prop', params.get('sr_ap_prop', 1.))
    return bool(record.get('sr_enabled', True)) and validate_ap_prop(prop) > 0


def sr_overhead_scale(ap_prop):
    """Extrapolate sampled SR overhead; disabled SR contributes zero."""
    prop = validate_ap_prop(ap_prop)
    return 1. / prop if prop else 0.

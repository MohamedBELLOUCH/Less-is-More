"""Experiment 4's explicit scenario settings; no generation or prediction on load."""

import json
from numbers import Integral
from pathlib import Path

import numpy as np

from ap_activation import validate_ap_means
from architectures import class_architectures
from cluster_environment import _validate_beta
from model_calibration import results_registry, sr
from python_radio import radio_config_from_params
from scenario_duration import validate_scenario_duration
from spatial_reuse_dqn.scheduling import validate_sr_parameters
from sta_arrivals import validate_sta_means
from threshold_sequences import RAPSOVA_PER_STA_AP, SR_MAX_THRESHOLD
from experiment_analysis.random_pareto_fronts import front_settings


DEFAULT_THRESHOLD_SCALING = {'rapsova_per_sta_ap': RAPSOVA_PER_STA_AP, 'sr': SR_MAX_THRESHOLD}


def actual_threshold_sequence(sequence, mdp_class, scaling=None):
    """Convert normalized thresholds once, immediately before a predictor call.

    The receiving RAPSOVA class determines n*m, even when its Xi was borrowed.
    Shared prediction engines continue to accept thresholds in actual reward units.
    """
    scaling = DEFAULT_THRESHOLD_SCALING if scaling is None else scaling
    values = np.asarray(sequence)
    if (values.ndim != 1 or values.dtype.kind not in 'iuf'
            or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
        raise ValueError('Normalized threshold sequences must contain finite values in [0, 1]')
    key = results_registry.class_key(mdp_class)
    if key.startswith('('):
        n, m = mdp_class
        factor = scaling['rapsova_per_sta_ap'] * n * m
    else:
        factor = scaling['sr']
    if isinstance(factor, bool) or not np.isfinite(factor) or factor <= 0:
        raise ValueError('Threshold scaling factors must be finite and positive')
    return values.astype(float) * factor


def load_objective_space_settings(path):
    """Reread the local JSON and normalize it to the existing scenario format.

    RAPSOVA retains integer channel keys and tuple dimensions, as in Experiment 1.
    SR retains the calibration pipeline's string channels and list dimensions.
    SR's redundant calibration Q/channel/alpha fields are derived from its explicit
    WLAN settings, so editing the top-level physical parameters takes effect.
    Its generated duration automatically covers H+1 complete aggregation rounds;
    a longer requested duration is preserved. The input JSON is never rewritten.
    """
    setup = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    controls = setup['experiment']
    for key, lower in (('horizon', 0), ('n_sobol_points', 1), ('sobol_seed', 0),
                       ('prediction_seed', 0), ('rapsova_scenario_seed', 0)):
        value = controls[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
            raise ValueError(f'experiment.{key} must be an integer >= {lower}')
        if key.endswith('seed') and value >= 2**32:
            raise ValueError(f'experiment.{key} must be smaller than 2**32')
    pairs = controls['rapsova_classes']
    if not isinstance(pairs, list) or not pairs:
        raise ValueError('experiment.rapsova_classes must be a nonempty list of (n, m) pairs')
    keys = [results_registry.class_key(pair) for pair in pairs]
    if len(set(keys)) != len(keys) or any(not key.startswith('(') for key in keys):
        raise ValueError('experiment.rapsova_classes must contain distinct (n, m) pairs')
    controls['sr_channel'] = results_registry.class_key(controls['sr_channel'])
    if controls['sr_channel'].startswith('('):
        raise ValueError('experiment.sr_channel must be a channel number')
    bounds = np.asarray(controls['threshold_bounds'])
    if (bounds.shape != (2,) or bounds.dtype.kind not in 'iuf'
            or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1] <= 1):
        raise ValueError('experiment.threshold_bounds must be increasing bounds within [0, 1]')
    scaling = controls.setdefault('threshold_scaling', dict(DEFAULT_THRESHOLD_SCALING))
    for key in DEFAULT_THRESHOLD_SCALING:
        value = scaling[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'experiment.threshold_scaling.{key} must be finite and positive')
    controls['pareto_fronts'] = front_settings(controls.get('pareto_fronts'))
    if not np.isfinite(controls['fixed_cca_dbm']):
        raise ValueError('experiment.fixed_cca_dbm must be finite')

    for name in ('rapsova', 'spatial_reuse'):
        params = setup[name]
        if params.get('radio_backend') != 'python' or params.get('training_device', 'cpu') != 'cpu':
            raise ValueError(f'{name} must use the Python backend and CPU')
        params['simulation_time_horizon'] = validate_scenario_duration(params)
        class_architectures(params)
        validate_sr_parameters(params)
        validate_ap_means(params['alpha_2'], params['alpha_3'])
        validate_sta_means(params['alpha_4'], params['alpha_5'])
        params['beta'] = _validate_beta(params['beta'])
        radio_config_from_params(params)

    rapsova = setup['rapsova']
    rapsova['channel_freqs'] = {int(key): value for key, value in rapsova['channel_freqs'].items()}
    for key in ('area_sides', 'controller_capacity'):
        rapsova[key] = tuple(rapsova[key])

    spatial = setup['spatial_reuse']
    channel = controls['sr_channel']
    if set(spatial['channel_freqs']) != {channel} or spatial.get('sr_enabled') is not True:
        raise ValueError('spatial_reuse must enable SR and configure only experiment.sr_channel')
    spatial['calibration'].update(
        Q=spatial['sr_upload_frequency'], channels=[channel],
        parameter_pairs=[[spatial['alpha_1'], spatial['alpha_7']]],
    )
    sr.validate_parameters(spatial)
    required = (controls['horizon'] + 1) * spatial['sr_upload_frequency'] * spatial['sr_time_step']
    spatial['simulation_time_horizon'] = max(spatial['simulation_time_horizon'], required)
    return setup

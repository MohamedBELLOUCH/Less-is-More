"""Physical episode-reward limits and audit records for bounded TEST forecasts."""
from copy import deepcopy

import numpy as np

from python_radio import radio_config_from_params, noise_power_dbm
from spatial_reuse_dqn.slot_environment import sinr_to_rate_mbps


def test_reward_bounds(scenario, classes, sr_options, *, rapsova_episode_length=None):
    """Conservative upper bounds in the existing cumulative-episode reward units."""
    params = scenario['simulation_params']
    radio = radio_config_from_params(params)
    if radio is None or params.get('reward_mode') != 'shannon_demand_load_v1':
        raise ValueError('Physical TEST bounds require the ns3-matched Shannon reward model')
    aps, stas = scenario['APs'], scenario['STAs']
    if not aps:
        raise ValueError('Physical TEST bounds require at least one AP')
    bandwidth = max(float(ap.bandwidth) for ap in aps)
    best_snr = max(float(ap.tx_power) - radio['reference_loss_db']
                   - float(noise_power_dbm(ap.bandwidth, radio)) for ap in aps)
    link_capacity = bandwidth * np.logaddexp(0., best_snr * np.log(10.) / 10.) / np.log(2.)
    demands = [float(rate) for sta in stas for rate in sta.data_rates]
    if not demands:
        demands = list(map(float, params['sta_base_params']['data_rates']))
    if not np.isfinite(demands).all() or min(demands) <= 0:
        raise ValueError('Physical TEST bounds require strictly positive finite STA demands')
    minimum_demand = min(demands)
    lengths = {}
    for agent in scenario['subcontrollers_agents'].values():
        lengths.setdefault(tuple(agent.MDP_class), set()).add(agent.episode_length)
    bounds = {}
    for key in classes:
        if isinstance(key, tuple):
            options = ({rapsova_episode_length} if rapsova_episode_length is not None
                       else lengths.get(key, {100}))
            if len(options) != 1:
                raise ValueError(f'Inconsistent episode lengths for class {key}')
            # Each attached STA has AP load >= 1. Demand smoothing is convex,
            # so demand >= minimum_demand; zero interference and 1 m maximize SNR.
            upper = next(iter(options)) * key[0] * link_capacity / (minimum_demand * np.log(2.))
        else:
            # One device's delivered rate cannot exceed the highest table rate.
            upper = sr_options['episode_length'] * sinr_to_rate_mbps(np.inf, bandwidth)
        if not np.isfinite(upper) or upper <= 0:
            raise ValueError(f'Cannot derive a finite positive reward limit for {key}')
        bounds[key] = (0., float(upper))
    return bounds


def limit_audit(bounds):
    if bounds is None:
        return None
    return dict(bounds=tuple(map(float, bounds)), forecast_count=0,
                limited_forecast_count=0, limited_episode_count=0, events=[])


def record_limits(audit, prediction, **context):
    if audit is None:
        return
    audit['forecast_count'] += 1
    details = prediction['reward_limit_audit']
    if details['limited_episode_count']:
        audit['limited_forecast_count'] += 1
        audit['limited_episode_count'] += details['limited_episode_count']
        audit['events'].append({**deepcopy(context), **deepcopy(details),
                                'log_ou_parameters': prediction['log_ou_parameters'].tolist()})

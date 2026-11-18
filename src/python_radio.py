"""Optional fast, interference-free radio matched to the ns-3 worker settings.

The reference distance is 1 m, including ns-3.45's constant loss below 1 m.
This matches the worker's propagation and nominal full-channel noise estimate;
packet bandwidth, interference and MAC effects still belong to ns-3.
"""
from numbers import Real
import numpy as np


def radio_config_from_params(params):
    mode = params.get('python_radio_model', 'legacy')
    if mode == 'legacy':
        return None
    if mode != 'ns3_matched':
        raise ValueError('python_radio_model must be legacy or ns3_matched')
    source = params.get('ns3', {})
    config = {}
    for key in ('path_loss_exponent', 'reference_loss_db', 'noise_figure_db'):
        value = source.get(key)
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f'ns3.{key} must be finite and nonnegative for Python radio matching')
        config[key] = float(value)
    return config


def configure_python_radio(aps, params):
    """Apply only to run-local nodes, keeping cached physical scenarios intact."""
    config = radio_config_from_params(params)
    for ap in aps:
        if config is not None:
            ap.python_radio_config = dict(config)
        elif hasattr(ap, 'python_radio_config'):
            del ap.python_radio_config


def path_loss_db(distance, config):
    return (config['reference_loss_db']
            + 10 * config['path_loss_exponent'] * np.log10(np.maximum(distance, 1.)))


def noise_power_dbm(bandwidth_mhz, config):
    # Match Snapshot() in ns3_backend/cpp/lim-wifi7.cc, including noise figure.
    return -174. + 10 * np.log10(np.asarray(bandwidth_mhz) * 1e6) + config['noise_figure_db']


def matched_link_snrs_db(stas, aps, t):
    """AP-by-STA SNR in dB, vectorized over all links, without demand/RNG draws."""
    config = aps[0].python_radio_config
    if any(getattr(ap, 'python_radio_config', None) != config for ap in aps):
        raise ValueError('All APs in a cluster must use the same Python radio configuration')
    distances = np.linalg.norm(
        np.asarray([ap.position for ap in aps])[:, None, :]
        - np.asarray([sta.get_position(t) for sta in stas])[None, :, :], axis=2)
    powers = np.asarray([ap.tx_power for ap in aps])[:, None]
    noise = noise_power_dbm([ap.bandwidth for ap in aps], config)[:, None]
    snrs = powers - path_loss_db(distances, config) - noise
    # Optional completed-slot interference observations supplied by Experiment 2.
    # Unconfigured experiments have zero interference, preserving their radio.
    interference = np.array([[getattr(sta, 'python_interference_mw', {}).get(ap.ap_id, 0.)
                              for sta in stas] for ap in aps])
    return snrs - 10 * np.log10(1 + interference / (10 ** (noise / 10)))

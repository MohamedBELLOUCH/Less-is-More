"""Replay frozen associations through the existing slotted SR contention kernel."""

import copy
import random

import numpy as np
from tqdm.auto import tqdm

from spatial_reuse_dqn.network_environment import NetworkSREnvironment
from .learning_performance import normalize_learning_performance


class _RecordedDemandRadio(NetworkSREnvironment):
    def demands(self, t, stas):
        # Reuse measured demands instead of drawing a new traffic realization.
        return self.recorded_demands.copy()


def replay_delivered_throughput(environment, measurements, params, *, seed=1042,
                                fixed_cca_dbm=-82., downlink_fraction=.5,
                                progress=True, name='Policy'):
    """Measure delivered UL+DL Mbps per STA on equal slots, without learning.

    Associations at slot starts are the actions from frozen-QDB evaluation.
    Decisions between slot boundaries take effect at the next slot start. Each
    policy begins with empty queues and receives identical measured traffic,
    positions, channels and seeded contention priorities. The kernel models
    carrier sensing, concurrent transmissions, interference, PHY rates and queues;
    packet backoff, collisions, ACKs and MAC overhead are not simulated.
    """
    dt = float(environment.time_step)
    times = np.asarray(measurements['evaluation_times'], dtype=float)
    start, end = measurements['evaluation_start_time'], measurements['evaluation_end_time']
    rates = np.asarray(measurements['evaluation_required_rates_mbps'], dtype=float)
    actions = np.asarray(measurements['evaluation_actions'])
    if (not np.isfinite(dt) or dt <= 0 or times.ndim != 1 or not len(times)
            or not np.isfinite(times).all() or start < 0 or end > environment.scenario_duration
            or not np.isclose(end - start, len(times) * dt, rtol=0, atol=1e-10)
            or not np.allclose(times, start + np.arange(len(times)) * dt, rtol=0, atol=1e-10)):
        raise ValueError('Recorded evaluation must cover complete, equally spaced slots')
    if (rates.shape != (len(times), environment.num_stas)
            or not np.isfinite(rates).all() or np.any(rates < 0)):
        raise ValueError('Expected finite nonnegative demands for every slot and STA')
    if (actions.shape != (len(times),) or actions.dtype.kind not in 'iu'
            or np.any(actions < 0) or np.any(actions >= environment.num_aps ** environment.num_stas)):
        raise ValueError('Expected one valid recorded association action per slot')
    if not np.isfinite(fixed_cca_dbm):
        raise ValueError('CCA threshold must be finite')
    env = copy.deepcopy(environment)
    radio_params = copy.deepcopy(params)
    radio_params['sr_time_step'] = dt
    radio = _RecordedDemandRadio(radio_params, history_length=1,
                                 downlink_fraction=downlink_fraction, seed=seed)
    ids = [sta.sta_id for sta in env.stas]
    delivered = np.zeros_like(rates)
    associations = []
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        for i, t in enumerate(tqdm(times, desc=f'{name}: slotted delivery', unit='slot', disable=not progress)):
            if not all(node.is_active(t) for node in (*env.stas, *env.aps)):
                raise ValueError('Target-class evaluation must keep all STAs and APs active')
            env.set_action(int(actions[i]), float(t))
            radio.recorded_demands = dict(zip(ids, rates[i]))
            row = radio.step(float(t), env.stas, env.aps, {}, initial_cca_dbm=fixed_cca_dbm)
            delivered[i] = [row['sta_rates_mbps'][sta_id] for sta_id in ids]
            associations.append([row['associations'][sta_id] for sta_id in ids])
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    return {
        'evaluation_start_time': float(start), 'evaluation_end_time': float(end),
        'evaluation_times': times.copy(), 'slot_duration': dt, 'sta_ids': tuple(ids),
        'sta_delivered_throughputs_mbps': delivered,
        'window_sta_delivered_throughputs_mbps': delivered.mean(axis=0),
        'mean_delivered_throughput_per_sta_mbps': float(delivered.mean()),
        'total_delivered_bits': float(delivered.sum() * dt * 1e6),
        'total_offered_bits': float(rates.sum() * dt * 1e6),
        'final_queued_bits': np.stack([radio.queues[sta_id] for sta_id in ids]),
        'required_rates_mbps': rates.copy(), 'association_ap_ids': np.asarray(associations),
        'seed': int(seed), 'fixed_cca_dbm': float(fixed_cca_dbm),
        'downlink_fraction': float(downlink_fraction), 'initial_queues': 'empty',
    }


def normalize_radar_metrics(values):
    """Columns: overhead, learning, Shannon throughput, Jain fairness, delivery.

    Benefits use value / max across compared policies, except Jain's natural
    [0,1] scale. Overhead uses min / value. If the minimum cost is zero, zero-cost
    policies score 1 and others 0. An all-zero benefit axis scores 0.
    """
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 5 or len(values) < 2
            or not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values[:, 3] > 1 + 1e-12)):
        raise ValueError('Radar requires five finite nonnegative metrics per policy, with Jain in [0,1]')
    normalized = np.zeros_like(values)
    best_cost = values[:, 0].min()
    normalized[:, 0] = (best_cost / values[:, 0] if best_cost > 0 else (values[:, 0] == 0).astype(float))
    normalized[:, 1] = normalize_learning_performance(values[:, 1])
    for column in (2, 4):
        maximum = values[:, column].max()
        if maximum > 0:
            normalized[:, column] = values[:, column] / maximum
    normalized[:, 3] = np.clip(values[:, 3], 0, 1)
    return normalized

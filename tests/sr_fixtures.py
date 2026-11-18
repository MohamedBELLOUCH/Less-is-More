"""Small deterministic SR trace fixtures for kernel tests."""
from copy import deepcopy
from numbers import Integral, Real
import numpy as np
from tqdm.auto import tqdm
from mobility import field_from_params, regions_from_params
from nodes import AP, STA
from spatial_reuse_dqn.slot_environment import SRTrace as SRToyScenario, _integer, _real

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

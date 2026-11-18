"""Legacy parameter validation and shared network timeline utilities."""

from collections.abc import Mapping
from numbers import Integral
import heapq

import numpy as np
from tqdm.auto import tqdm

from architectures import architecture_classes, class_architectures
from ap_activation import APActivation, validate_ap_means
from ap_placement import positions_from_params
from nodes import AP, STA
from sta_arrivals import STAArrivals, validate_sta_means
from mobility import field_from_params, regions_from_params
from utils import partitioning_APs, partitioning_stas, update_closest_APs
from response_timing import apply_response_timing
from spatial_reuse_dqn.scheduling import validate_sr_horizons, completed_sr_rounds


def validate_mdp_horizons(params):
    capacity = params["controller_capacity"]
    if len(capacity) != 2 or any(
        isinstance(v, bool) or not isinstance(v, Integral) or v < 2
        for v in capacity
    ):
        raise ValueError("controller_capacity must contain two integers >= 2")
    expected = {(n, m) for n in range(2, capacity[0] + 1)
                for m in range(2, capacity[1] + 1)}
    horizons = params.get("mdp_horizons", dict.fromkeys(expected, 0))
    if not isinstance(horizons, Mapping) or set(horizons) != expected:
        raise ValueError(f"mdp_horizons must specify every MDP class: {sorted(expected)}")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0
           for v in horizons.values()):
        raise ValueError("MDP horizons must be nonnegative integer occurrence counts")
    limit = params.get("max_generation_steps")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1
    ):
        raise ValueError("max_generation_steps must be a positive integer or None")
    return dict(horizons)


class NetworkTimeline:
    """Merge AP transitions, STA arrivals/departures, and the mobility time grid."""

    def __init__(self, params, placement=None):
        self.params = params
        self.dt = params["time_step"]
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("time_step must be positive and finite")
        validate_ap_means(params["alpha_2"], params["alpha_3"])
        validate_sta_means(params["alpha_4"], params["alpha_5"])
        self.regions = regions_from_params(params)
        self.mobility_field = field_from_params(params)
        positions = positions_from_params(params, placement)
        radio = params["ap_base_params"]
        frequencies = list(params["channel_freqs"].values())
        self.aps = [AP(i, position, [], np.random.choice(frequencies),
                       radio["bandwidth"], radio["tx_power"], radio["psd_noise"],
                       radio["shadowing_loss"], radio["breakpoint_dist"])
                    for i, position in enumerate(positions)]
        self.stas = []
        self.ap_states = [APActivation(params["alpha_2"], params["alpha_3"])
                          for _ in self.aps]
        for ap, process in zip(self.aps, self.ap_states):
            ap.activation_durations = process.intervals
        self.arrivals = STAArrivals(params["alpha_4"], params["alpha_5"])
        self.active_stas = {}
        self.departures = []

    def __iter__(self):
        p = 0
        t = 0.0
        while True:
            active_aps = [ap for ap, process in zip(self.aps, self.ap_states)
                          if process.advance(t)]
            active_stas = self._advance_stas(t)
            if t == p * self.dt:
                self.covered_until = (p + 1) * self.dt
                p += 1
            yield t, active_stas, active_aps
            # Preserve all activation/arrival/departure events between grid ticks.
            t = min(p * self.dt, self.arrivals.next_arrival,
                    self.departures[0][0] if self.departures else np.inf,
                    min((sta.next_mobility_time for sta in self.active_stas.values()), default=np.inf),
                    min((process.next_change for process in self.ap_states), default=np.inf))

    def _advance_stas(self, t):
        while self.departures and self.departures[0][0] <= t:
            _, identifier = heapq.heappop(self.departures)
            del self.active_stas[identifier]
        while self.arrivals.next_arrival <= t:
            arrival, sojourn = self.arrivals.pop_next()
            base = self.params["sta_base_params"]
            sta = STA(
                len(self.stas), arrival, sojourn, self.regions.sample(),
                base["data_rates"], self.dt, trajectory_horizon=0,
                alpha_6=self.params["alpha_6"], mobility_field=self.mobility_field,
            )
            self.stas.append(sta)
            self.active_stas[sta.sta_id] = sta
            heapq.heappush(self.departures, (arrival + sojourn, sta.sta_id))
        for sta in self.active_stas.values():
            sta.ensure_position_at(t)
        return list(self.active_stas.values())


def generate_class_limited_scenario(params, placement=None, *, generation_steps=None):
    """Compatibility entry point: generation now uses physical duration (default 100s).

    Occurrence horizons no longer stop generation. Prefer generate_and_save_scenario.
    """
    from scenario_generation import generate_and_save_scenario
    return generate_and_save_scenario(params, AP_placement_function=placement,
                                      generation_steps=generation_steps, save=False)

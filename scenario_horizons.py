"""Occurrence-limited scenario generation, without a fixed end time."""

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
    horizons = params["mdp_horizons"]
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
    """Count cluster class entries and stop when every count exceeds its horizon.

    Repeated decision steps in an unchanged class are one observation. The same
    class in two clusters contributes two observations. An AP-set change creates
    new clusters. Process all clusters at a time instant before testing completion.
    """
    horizons = validate_mdp_horizons(params)
    if generation_steps is not None and (
            isinstance(generation_steps, bool) or not isinstance(generation_steps, Integral)
            or generation_steps < 2):
        raise ValueError('generation_steps must be an integer >= 2 or None')
    sr_horizons = validate_sr_horizons(params) if params.get('sr_enabled', False) else {}
    sr_counts = dict.fromkeys(sr_horizons, 0)
    selected_architectures = class_architectures(params)
    timeline = NetworkTimeline(params, placement)
    if len(timeline.aps) < params["controller_capacity"][1]:
        raise ValueError(
            f"Sampled {len(timeline.aps)} APs; at least {params['controller_capacity'][1]} "
            "are needed to realize every requested MDP class. Generate a new scenario "
            "or increase N_APs (the expected AP count)."
        )
    counts = dict.fromkeys(horizons, 0)
    observations = []
    clusters, records, free_stas, decision_times = {}, {}, {}, {}
    h, previous_aps = -1, None
    limit = params.get("max_generation_steps")
    with tqdm(total=sum(v + 1 for v in horizons.values()) + sum(v + 1 for v in sr_horizons.values()),
              desc="MDP class observations") as progress:
        for step, (t, active_stas, active_aps) in enumerate(timeline):
            ap_ids = tuple(ap.ap_id for ap in active_aps)
            if ap_ids != previous_aps:
                h += 1
                previous_aps = ap_ids
                ap_groups = partitioning_APs(active_aps, max_aps=params["controller_capacity"][1])
                clusters[h] = {i: {} for i in range(len(ap_groups))}
                last_pairs = [None] * len(ap_groups)
                last_members = [None] * len(ap_groups)
                interval_ids = [-1] * len(ap_groups)
                for i, group in enumerate(ap_groups):
                    for ap in group:
                        ap.cluster_membership_history[step] = i
            update_closest_APs(active_stas, active_aps, t)
            sta_groups = partitioning_stas(active_stas, ap_groups)
            free_stas[t] = []
            decision_times[t] = []
            for i, (stas, aps) in enumerate(zip(sta_groups, ap_groups)):
                pair = len(stas), len(aps)
                members = tuple(sta.sta_id for sta in stas), tuple(ap.ap_id for ap in aps)
                if pair != last_pairs[i]:
                    last_pairs[i] = pair
                    if pair in counts:
                        counts[pair] += 1
                        observations.append((t, (h, i), pair))
                        if counts[pair] <= horizons[pair] + 1:
                            progress.update(1)
                # Changing members requires a fresh agent even if class size stays
                # fixed; it does not add a class observation in that case.
                if members != last_members[i]:
                    interval_ids[i] += 1
                    last_members[i] = members
                    j = interval_ids[i]
                    clusters[h][i][j] = [list(members[0]), list(members[1])]
                    if pair in counts:
                        records[h, i, j] = []
                identifier = h, i, interval_ids[i]
                if pair in counts:
                    records[identifier].append(t)
                    decision_times[t].append(identifier)
                else:
                    for sta in stas:
                        best = max(aps, key=lambda ap: ap.calculate_rssi(sta.get_position(t)))
                        free_stas[t].append((sta.sta_id, best.ap_id))
            # With no active APs, explicitly disconnect all active STAs.
            if not active_aps:
                free_stas[t] = [(sta.sta_id, None) for sta in active_stas]
            # One observation per scheduled channel round, not per active AP.
            # Rounds occur after Q completed SR slots, even with no uploads.
            if sr_horizons:
                rounds = completed_sr_rounds(t, params)
                for channel, horizon in sr_horizons.items():
                    progress.update(min(rounds, horizon + 1) - min(sr_counts[channel], horizon + 1))
                    sr_counts[channel] = rounds
            if (all(counts[pair] > horizon for pair, horizon in horizons.items())
                    and all(sr_counts[ch] > horizon for ch, horizon in sr_horizons.items())):
                stopping_reason = 'all_mdp_horizons_exceeded'
                break
            if generation_steps is not None and step + 1 >= generation_steps:
                stopping_reason = 'generation_step_limit'
                break
            if limit is not None and step + 1 >= limit:
                missing = {pair: {"observed": counts[pair], "horizon": horizon}
                           for pair, horizon in horizons.items() if counts[pair] <= horizon}
                raise RuntimeError(
                    f"MDP horizons not exceeded after {limit} steps; unmet classes: {missing}; "
                    f"SR counts: {sr_counts}"
                )

    agents = {}
    for identifier, times in records.items():
        sta_ids, ap_ids = clusters[identifier[0]][identifier[1]][identifier[2]]
        _, _, subcontroller_class = architecture_classes(
            selected_architectures[len(sta_ids), len(ap_ids)]
        )
        agents[identifier] = subcontroller_class(
            identifier, times[0], times[-1], sta_ids, ap_ids, len(times),
            episode_length=100,
        )
    return apply_response_timing({
        "STAs": timeline.stas, "APs": timeline.aps,
        "decision_times_dict": decision_times, "Clusters": clusters,
        "subcontrollers_agents": agents, "Free_STAs": free_stas,
        "simulation_params": params,
        "mobility_field": getattr(timeline, 'mobility_field', None),
        "mdp_observation_counts": counts, "mdp_observations": observations,
        "sr_mdp_observation_counts": sr_counts,
        "stopping_time": t,
        "generated_duration": getattr(timeline, "covered_until", (step + 1) * params["time_step"]),
        "stopping_reason": stopping_reason,
    })

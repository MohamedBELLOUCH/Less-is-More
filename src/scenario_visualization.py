"""Read-only network snapshots from a generated scenario, at arbitrary times."""

from bisect import bisect_right
from numbers import Real

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def network_snapshot_data(scenario, time, *, target_class=(5, 3)):
    """Return independent plotting data without advancing a scenario or a policy.

    Only active nodes are included. Positions are read from saved trajectories;
    ordinary Euclidean Voronoi cells use all active APs and are clipped to the
    deployment rectangle. Cell vertices and AP IDs share the same list order.
    AP clusters come from saved event-indexed histories; STAs join the cluster
    of their nearest active AP, as in scenario generation. A cluster's spatial
    range is the union of its AP cells, stored as their component polygons.
    No Matplotlib objects or style settings are stored in the returned dictionary.
    """
    from model_calibration.geometry import bounded_voronoi_cells

    end = float(scenario['stopping_time'])
    if (isinstance(time, (bool, np.bool_)) or not isinstance(time, Real)
            or not np.isfinite(time) or not 0 <= time <= end):
        raise ValueError(f'TIME must be a finite number in [0, {end:g}] seconds')
    time = float(time)
    aps = [ap for ap in scenario['APs'] if ap.is_active(time)]
    stas = [sta for sta in scenario['STAs'] if sta.is_active(time)]
    ap_xy = np.array([ap.position for ap in aps], dtype=float).reshape(-1, 2)
    sta_xy = np.array([sta.get_position(time) for sta in stas], dtype=float).reshape(-1, 2)
    width, height = scenario['simulation_params']['area_sides']
    window = (0., float(width), 0., float(height))
    cells = bounded_voronoi_cells(ap_xy, window) if aps else []
    vertices = [np.array(cell.exterior.coords, dtype=float).reshape(-1, 2)
                for cell in cells]
    times = sorted(scenario['decision_times_dict'])
    if not times:
        raise ValueError('The scenario has no saved event instants')
    step = bisect_right(times, time) - 1
    clusters, ap_cluster_ids = {}, []
    for index, ap in enumerate(aps):
        keys = sorted(ap.cluster_membership_history)
        history_index = bisect_right(keys, step) - 1
        if history_index < 0:
            raise ValueError(f'Missing cluster history for AP {ap.ap_id} at TIME={time:g}')
        cluster = ap.cluster_membership_history[keys[history_index]]
        ap_cluster_ids.append(cluster)
        members = clusters.setdefault(cluster, {'ap_indices': [], 'sta_indices': []})
        members['ap_indices'].append(index)
    sta_cluster_ids = [None] * len(stas)
    sta_nearest_ap_ids = [None] * len(stas)
    if aps:
        for index, position in enumerate(sta_xy):
            nearest = int(np.argmin(np.linalg.norm(ap_xy - position, axis=1)))
            cluster = ap_cluster_ids[nearest]
            sta_cluster_ids[index] = cluster
            sta_nearest_ap_ids[index] = aps[nearest].ap_id
            clusters[cluster]['sta_indices'].append(index)
    for members in clusters.values():
        members['mdp_class'] = (len(members['sta_indices']), len(members['ap_indices']))
        members['is_target'] = members['mdp_class'] == tuple(target_class)
        members['spatial_range_cells_m'] = [vertices[i] for i in members['ap_indices']]
    return {
        'time_s': time,
        'window_m': window,
        'ap_ids': [ap.ap_id for ap in aps],
        'ap_positions_m': ap_xy,
        'sta_ids': [sta.sta_id for sta in stas],
        'sta_positions_m': sta_xy,
        'voronoi_cells_m': vertices,
        'voronoi_metric': 'Euclidean distance to active APs',
        'ap_cluster_ids': ap_cluster_ids,
        'sta_cluster_ids': sta_cluster_ids,
        'sta_nearest_ap_ids': sta_nearest_ap_ids,
        'clusters': clusters,
        'target_class': tuple(target_class),
        'target_cluster_ids': [cluster for cluster, members in sorted(clusters.items())
                               if members['is_target']],
        'scenario_seed': scenario.get('experiment_seed'),
        'scenario_duration_s': end,
    }


def plot_scenario_network(scenario, time, *, target_class=(5, 3), show_regions=True,
                          show_inactive_aps=True, label_stas=False, figsize=(10, 8)):
    """Plot saved activity, mobility and AP partitions without running a policy.

    AP partition histories index master events, not time/time_step. At the given
    time, assign each active STA to the cluster containing its nearest active AP,
    matching scenario generation. Colours represent cluster membership, not
    learned STA-to-AP associations. Positions use existing trajectories only.
    """
    times = sorted(scenario['decision_times_dict'])
    if not times:
        raise ValueError('The scenario has no saved event instants')
    end = float(scenario.get('stopping_time', times[-1]))
    if (isinstance(time, (bool, np.bool_)) or not isinstance(time, Real)
            or not np.isfinite(time) or not 0 <= time <= end):
        raise ValueError(f'TIME must be a finite number in [0, {end:g}] seconds')
    time = float(time)
    step = bisect_right(times, time) - 1
    active_aps = [ap for ap in scenario['APs'] if ap.is_active(time)]
    active_stas = [sta for sta in scenario['STAs'] if sta.is_active(time)]
    groups, ap_groups = {}, {}
    for ap in active_aps:
        keys = sorted(ap.cluster_membership_history)
        index = bisect_right(keys, step) - 1
        if index < 0:
            raise ValueError(f'Missing cluster history for AP {ap.ap_id} at TIME={time:g}')
        cluster = ap.cluster_membership_history[keys[index]]
        groups.setdefault(cluster, {'aps': [], 'stas': []})['aps'].append(ap)
        ap_groups[ap.ap_id] = cluster
    positions = {sta.sta_id: np.asarray(sta.get_position(time)) for sta in active_stas}
    if active_aps:
        ap_positions = np.array([ap.position for ap in active_aps])
        for sta in active_stas:
            nearest = int(np.argmin(np.linalg.norm(ap_positions - positions[sta.sta_id], axis=1)))
            groups[ap_groups[active_aps[nearest].ap_id]]['stas'].append(sta)

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    palette = plt.get_cmap('tab20')
    if show_inactive_aps:
        inactive = [ap.position for ap in scenario['APs'] if not ap.is_active(time)]
        if inactive:
            xy = np.asarray(inactive)
            ax.scatter(xy[:, 0], xy[:, 1], marker='x', color='lightgray', s=55,
                       label='Inactive APs', zorder=1)
    for i, (cluster, members) in enumerate(sorted(groups.items())):
        aps, stas = members['aps'], members['stas']
        pair = len(stas), len(aps)
        target = pair == tuple(target_class)
        color = palette(i % palette.N)
        xy = np.array([ap.position for ap in aps])
        label = f'Cluster {cluster}: {pair[0]} STAs, {pair[1]} APs' + (' [target]' if target else '')
        ax.scatter(xy[:, 0], xy[:, 1], marker='^', color=color, s=115,
                   edgecolors='black', linewidths=.7, label=label, zorder=4)
        if target:
            ax.scatter(xy[:, 0], xy[:, 1], marker='o', facecolors='none',
                       edgecolors='black', linewidths=1.5, s=260, zorder=3)
        for ap in aps:
            ax.annotate(f'AP {ap.ap_id}', ap.position, xytext=(5, 5),
                        textcoords='offset points', fontsize=8)
        for sta in stas:
            position = positions[sta.sta_id]
            if show_regions:
                xmin, xmax, ymin, ymax = sta.area
                ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                       fill=False, edgecolor=color, linestyle='--', alpha=.35))
            ax.scatter(*position, marker='o', color=color, s=24, zorder=5)
            if label_stas:
                ax.annotate(f'STA {sta.sta_id}', position, xytext=(4, -10),
                            textcoords='offset points', fontsize=7)
    if active_stas and not active_aps:
        xy = np.array(list(positions.values()))
        ax.scatter(xy[:, 0], xy[:, 1], marker='o', color='gray', s=24,
                   label='Active STAs (no active AP)', zorder=5)
        if show_regions:
            for sta in active_stas:
                xmin, xmax, ymin, ymax = sta.area
                ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                       fill=False, edgecolor='gray', linestyle='--', alpha=.35))
    width, height = scenario['simulation_params']['area_sides']
    ax.set(xlim=(0, width), ylim=(0, height), xlabel='x (m)', ylabel='y (m)',
           title=f'Network at TIME = {time:g} s | {len(active_stas)} active STAs, {len(active_aps)} active APs')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.15)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.), fontsize=8)
    ax.text(0., -.1, 'Triangles: APs | Circles: STAs | Dashed rectangles: STA mobility regions',
            transform=ax.transAxes, fontsize=8)
    return fig, ax

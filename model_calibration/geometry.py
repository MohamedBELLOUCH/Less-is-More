"""Exact-size AP clusters with rectangles inside their full-deployment cells."""

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

from ap_placement import neyman_scott_AP_placement
from constrained_clustering import kmeans_constrained_single
from mobility import STARegionSampler


def bounded_voronoi_cells(positions, window):
    """Clip W by pairwise nearest-site half-planes, including leftover APs.

    Unlike an unbounded Voronoi construction, this also works for two sites
    and collinear deployments. Coordinates are never perturbed for Qhull.
    """
    sites = np.asarray(positions, dtype=float)
    if (sites.ndim != 2 or sites.shape[1] != 2 or not len(sites)
            or not np.isfinite(sites).all()
            or len(np.unique(sites, axis=0)) != len(sites)):
        raise ValueError('AP positions must be distinct finite 2-D points')
    xmin, xmax, ymin, ymax = window
    if not np.isfinite(window).all() or xmin >= xmax or ymin >= ymax:
        raise ValueError('window must be (xmin, xmax, ymin, ymax) with positive area')
    cells = []
    for i, site in enumerate(sites):
        vertices = [np.array(v, float) for v in
                    [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]]
        for j, other in enumerate(sites):
            if i == j or not vertices:
                continue
            normal = other - site
            middle = (other + site) / 2
            clipped = []
            for start, end in zip(vertices, vertices[1:] + vertices[:1]):
                a, b = np.dot(start - middle, normal), np.dot(end - middle, normal)
                if a <= 0:
                    clipped.append(start)
                if (a <= 0) != (b <= 0):
                    clipped.append(start + a / (a - b) * (end - start))
            vertices = clipped
        cells.append(Polygon(vertices) if len(vertices) >= 3 else Polygon())
    return cells


def sample_regions(allowed, n, params, rng, max_attempts=100000):
    """Condition the existing normal-side rectangle proposals on full coverage.

    Testing the entire polygon (not only its corners) respects holes and
    nonconvex boundaries of a union of Voronoi cells. No side is clipped.
    """
    width, height = params['area_sides']
    sampler = STARegionSampler((0, width, 0, height), params['sta_region_side_mean'],
                               params['sta_region_side_variance'], params['alpha_6'], rng)
    covered = prep(allowed)
    regions = []
    for _ in range(n):
        for _ in range(max_attempts):
            region = sampler.sample()
            xmin, xmax, ymin, ymax = region
            if covered.covers(box(xmin, ymin, xmax, ymax)):
                regions.append(region)
                break
        else:
            raise ValueError('Cannot fit a STA mobility rectangle inside this cluster\'s '
                             'Voronoi union; check rectangle sizes, AP density and area, '
                             'or increase calibration.geometry.region_max_attempts.')
    return regions


def generate_cluster_pairs(params, n, m, alpha_1, *, rng=None):
    """Implement the cluster-generation algorithm; retain the complete geometry."""
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < low
           for v, low in ((n, 1), (m, 2))):
        raise ValueError('n must be a positive integer and m an integer >= 2')
    rng = np.random.default_rng() if rng is None else rng
    options = params.get('calibration', {}).get('geometry', {})
    width, height = params['area_sides']
    window = (0., width, 0., height)
    for attempt in range(options.get('deployment_max_attempts', 1000)):
        positions = neyman_scott_AP_placement(
            params['N_APs'], window, alpha_1, params['ap_placement_sigma'], rng)
        if len(positions) >= m:
            break
    else:
        raise ValueError('AP placement repeatedly produced fewer than m APs; increase N_APs')
    k = len(positions) // m
    selected = rng.choice(len(positions), size=k * m, replace=False)
    labels, _, _, _ = kmeans_constrained_single(
        positions[selected].copy(), k, tau_h=np.full(k, m, dtype=int), size_max=m,
        max_iter=options.get('kmeans_max_iter', 400),
        random_state=int(rng.integers(0, 2**31 - 1)))
    cells = bounded_voronoi_cells(positions, window)
    pairs = []
    for label in range(k):
        indices = selected[labels == label]
        if len(indices) != m:
            raise RuntimeError('Constrained K-means did not return exactly m APs per cluster')
        allowed = unary_union([cells[i] for i in indices])
        regions = sample_regions(allowed, n, params, rng,
                                 options.get('region_max_attempts', 100000))
        pairs.append({'ap_indices': indices, 'ap_positions': positions[indices].copy(),
                      'sta_regions': regions, 'allowed_region_wkb': allowed.wkb})
    return {'all_ap_positions': positions, 'selected_ap_indices': selected,
            'window': window, 'alpha_1': float(alpha_1), 'placement_attempts': attempt + 1,
            'pairs': pairs}

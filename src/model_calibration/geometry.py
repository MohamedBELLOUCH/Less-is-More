"""Exact-size AP clusters with rectangles inside their full-deployment cells."""

import numpy as np
from shapely import box, covers, prepare, union_all
from shapely.geometry import Polygon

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


def _region_proposals(sampler, bounds, rng, count):
    """Propose locally, correcting for the original full-window placement law.

    For sides s, uniform placement in bounding box B has density 1/A_B(s),
    versus 1/A_W(s) in the original network window W. Accept with probability
    [A_B(s)/A_W(s)] / [area(B)/area(W)] before testing polygon coverage. The
    denominator bounds the ratio for every positive s. Thus accepted rectangles
    have exactly the original law conditioned on containment, including its
    independent normal side proposals and mobility-lattice constraint.
    """
    low, high = np.asarray(bounds)[[0, 1]], np.asarray(bounds)[[2, 3]]
    extents = high - low
    sides = rng.normal(sampler.side_mean, sampler.side_std, size=(count, 2))
    sides = sides[np.isfinite(sides).all(axis=1) & (sides > 0).all(axis=1)
                  & (sides <= extents).all(axis=1)]
    if not len(sides):
        return np.empty((0, 4))
    local_space = extents - sides
    window_space = sampler.extents - sides
    # If an axis spans W exactly, its placement law is already unchanged,
    # including the zero-width placement interval for a constant full-width side.
    ratio = np.divide(local_space, window_space, out=np.ones_like(sides),
                      where=window_space > 0)
    acceptance = np.prod(ratio * (sampler.extents / extents), axis=1)
    sides = sides[rng.uniform(size=len(sides)) < acceptance]
    lower = rng.uniform(low, high - sides)
    upper = lower + sides
    sizes = np.floor(upper / sampler.alpha_6) - np.ceil(lower / sampler.alpha_6) + 1
    valid = (sizes >= 1).all(axis=1) & (np.prod(sizes, axis=1) >= 2)
    return np.column_stack((lower[:, 0], upper[:, 0], lower[:, 1], upper[:, 1]))[valid]


def sample_regions(allowed, n, params, rng, max_attempts=100000):
    """Condition the existing normal-side rectangle model on full coverage.

    Testing the entire polygon (not only its corners) respects holes and
    nonconvex boundaries of a union of Voronoi cells. No side is clipped.
    Bounded, batched proposals avoid wasting attempts elsewhere in the network.
    """
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           or v < 1 for v in (n, max_attempts)):
        raise ValueError('n and region_max_attempts must be positive integers')
    width, height = params['area_sides']
    sampler = STARegionSampler((0, width, 0, height), params['sta_region_side_mean'],
                               params['sta_region_side_variance'], params['alpha_6'], rng)
    allowed = allowed.intersection(box(0, 0, width, height))
    if allowed.is_empty or not allowed.is_valid or allowed.area <= 0:
        raise ValueError('STA mobility region requires a nonempty valid cluster polygon')
    bounds = np.asarray(allowed.bounds)
    extents = bounds[2:] - bounds[:2]
    if sampler.side_std == 0 and np.any(sampler.side_mean > extents):
        raise ValueError('Constant STA rectangle sides exceed the cluster bounding box; '
                         'the configured geometry is infeasible')
    prepare(allowed)
    regions = []
    for sta in range(n):
        for start in range(0, max_attempts, 256):
            candidates = _region_proposals(
                sampler, bounds, rng, min(256, max_attempts - start))
            rectangles = box(candidates[:, 0], candidates[:, 2],
                             candidates[:, 1], candidates[:, 3])
            accepted = np.flatnonzero(covers(allowed, rectangles))
            if len(accepted):
                regions.append(tuple(map(float, candidates[accepted[0]])))
                break
        else:
            raise ValueError(
                f'STA rectangle sampling exhausted {max_attempts} local proposals for '
                f'STA {sta + 1}/{n}; cluster area={allowed.area:.6g} m^2, '
                f'bounding box={extents[0]:.6g} x {extents[1]:.6g} m, '
                f'side mean={sampler.side_mean:g} m, variance={sampler.side_std**2:g} m^2. '
                'This is a geometry-sampling failure before fitting Xi; it does not '
                'prove that no rectangle fits. Check the geometry or increase '
                'calibration.geometry.region_max_attempts.')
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
        # Independently clipped cells may disagree at shared edges by a few ulps.
        # Snap the union to a common grid (5e-11 m for a 50 m window) to avoid
        # artificial gaps that reject rectangles crossing adjacent AP cells.
        precision = max(1., width, height) * 1e-12
        allowed = union_all([cells[i] for i in indices], grid_size=precision)
        try:
            regions = sample_regions(allowed, n, params, rng,
                                     options.get('region_max_attempts', 100000))
        except ValueError as exc:
            raise ValueError(f'Cluster {label + 1}/{k} ({n} STAs, {m} APs): {exc}') from exc
        pairs.append({'ap_indices': indices, 'ap_positions': positions[indices].copy(),
                      'sta_regions': regions, 'allowed_region_wkb': allowed.wkb})
    return {'all_ap_positions': positions, 'selected_ap_indices': selected,
            'window': window, 'alpha_1': float(alpha_1), 'placement_attempts': attempt + 1,
            'pairs': pairs}

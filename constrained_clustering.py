import numpy as np
import scipy.sparse as sp
import random
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.utils.extmath import row_norms, squared_norm, cartesian
from sklearn.utils.validation import check_array, check_random_state, as_float_array, check_is_fitted
from ortools.graph.python.min_cost_flow import SimpleMinCostFlow
import matplotlib.pyplot as plt
from matplotlib import gridspec
import time
from sklearn.metrics import pairwise_distances

def minimum_cost_flow_problem_graph(X, C, D, size_min, size_max):
    # Setup minimum cost flow formulation graph
    # Vertices indexes:
    # X-nodes: [0, n(x)-1], C-nodes: [n(X), n(X)+n(C)-1], C-dummy nodes:[n(X)+n(C), n(X)+2*n(C)-1],
    # Artificial node: [n(X)+2*n(C), n(X)+2*n(C)+1-1]

    # Create indices of nodes
    n_X = X.shape[0]
    n_C = C.shape[0]
    X_ix = np.arange(n_X)
    C_dummy_ix = np.arange(X_ix[-1] + 1, X_ix[-1] + 1 + n_C)
    C_ix = np.arange(C_dummy_ix[-1] + 1, C_dummy_ix[-1] + 1 + n_C)
    art_ix = C_ix[-1] + 1

    # Edges
    edges_X_C_dummy = cartesian([X_ix, C_dummy_ix])  # All X's connect to all C dummy nodes (C')
    edges_C_dummy_C = np.stack([C_dummy_ix, C_ix], axis=1)  # Each C' connects to a corresponding C (centroid)
    edges_C_art = np.stack([C_ix, art_ix * np.ones(n_C)], axis=1)  # All C connect to artificial node

    edges = np.concatenate([edges_X_C_dummy, edges_C_dummy_C, edges_C_art])

    # Costs
    costs_X_C_dummy = D.reshape(D.size)
    costs = np.concatenate([costs_X_C_dummy, np.zeros(edges.shape[0] - len(costs_X_C_dummy))])

    # Capacities - can set for max-k
    capacities_C_dummy_C = size_max * np.ones(n_C)
    cap_non = n_X  # The total supply and therefore wont restrict flow
    capacities = np.concatenate([
        np.ones(edges_X_C_dummy.shape[0]),
        capacities_C_dummy_C,
        cap_non * np.ones(n_C)
    ])

    # Sources and sinks
    supplies_X = np.ones(n_X)
    supplies_C = -1 * size_min * np.ones(n_C)  # Demand node
    supplies_art = -1 * (n_X - n_C * size_min)  # Demand node
    supplies = np.concatenate([
        supplies_X,
        np.zeros(n_C),  # C_dummies
        supplies_C,
        [supplies_art]
    ])

    # All arrays must be of int dtype for `SimpleMinCostFlow`
    edges = edges.astype('int32')
    costs = np.around(costs * 1000, 0).astype('int32')  # Times by 1000 to give extra precision
    capacities = capacities.astype('int32')
    supplies = supplies.astype('int32')

    return edges, costs, capacities, supplies, n_C, n_X


def minimum_cost_flow_problem_graph(X, C, D, tau_h, size_max):
    """
    Setup minimum cost flow formulation graph for Constrained K-Means.

    Parameters:
    - X: numpy array of shape (n_X, n), data points.
    - C: numpy array of shape (n_C, n), cluster centers.
    - D: numpy array of shape (n_X, n_C), squared Euclidean distances.
    - tau_h: numpy array of shape (n_C,), minimum number of points per cluster.
    - size_max: int, maximum number of points per cluster.

    Returns:
    - edges: numpy array of shape (n_edges, 2), edges in the flow graph.
    - costs: numpy array of shape (n_edges,), costs for each edge.
    - capacities: numpy array of shape (n_edges,), capacities for each edge.
    - supplies: numpy array of shape (n_nodes,), supplies/demands for each node.
    - n_C: int, number of clusters.
    - n_X: int, number of data points.
    """
    # Create indices of nodes
    n_X = X.shape[0]
    n_C = C.shape[0]
    X_ix = np.arange(n_X)
    C_dummy_ix = np.arange(X_ix[-1] + 1, X_ix[-1] + 1 + n_C)
    C_ix = np.arange(C_dummy_ix[-1] + 1, C_dummy_ix[-1] + 1 + n_C)
    art_ix = C_ix[-1] + 1

    # Edges
    edges_X_C_dummy = cartesian([X_ix, C_dummy_ix])  # All X's connect to all C dummy nodes (C')
    edges_C_dummy_C = np.stack([C_dummy_ix, C_ix], axis=1)  # Each C' connects to a corresponding C
    edges_C_art = np.stack([C_ix, art_ix * np.ones(n_C, dtype=int)], axis=1)  # All C connect to artificial node
    edges = np.concatenate([edges_X_C_dummy, edges_C_dummy_C, edges_C_art])

    # Costs
    costs_X_C_dummy = D.reshape(D.size)
    costs = np.concatenate([costs_X_C_dummy, np.zeros(edges.shape[0] - len(costs_X_C_dummy))])

    # Capacities
    capacities_C_dummy_C = size_max * np.ones(n_C)
    cap_non = n_X  # Total supply, won't restrict flow
    capacities = np.concatenate([
        np.ones(edges_X_C_dummy.shape[0]),
        capacities_C_dummy_C,
        cap_non * np.ones(n_C)
    ])

    # Sources and sinks
    supplies_X = np.ones(n_X)
    supplies_C = -tau_h  # Demand nodes with individual minimum sizes
    supplies_art = -(n_X - np.sum(tau_h))  # Demand node to balance flow
    supplies = np.concatenate([
        supplies_X,
        np.zeros(n_C),  # C_dummies
        supplies_C,
        [supplies_art]
    ])

    # Ensure all arrays are of int dtype for SimpleMinCostFlow
    edges = edges.astype('int32')
    costs = np.around(costs * 1000, 0).astype('int32')  # Scale for precision
    capacities = capacities.astype('int32')
    supplies = supplies.astype('int32')

    return edges, costs, capacities, supplies, n_C, n_X


def solve_min_cost_flow_graph(edges, costs, capacities, supplies, n_C, n_X):

    min_cost_flow = SimpleMinCostFlow()

    if (edges.dtype != 'int32') or (costs.dtype != 'int32') \
            or (capacities.dtype != 'int32') or (supplies.dtype != 'int32'):
        raise ValueError("`edges`, `costs`, `capacities`, `supplies` must all be int dtype")

    N_edges = edges.shape[0]
    N_nodes = len(supplies)

    min_cost_flow.add_arcs_with_capacity_and_unit_cost(edges[:, 0], edges[:, 1], capacities, costs)

    min_cost_flow.set_nodes_supplies(np.arange(len(supplies)), supplies)

    if min_cost_flow.solve() != min_cost_flow.OPTIMAL:
        raise Exception('There was an issue with the min cost flow input.')

    # Assignment
    labels_M = np.array([min_cost_flow.flow(i) for i in range(n_X * n_C)]).reshape(n_X, n_C).astype('int32')

    labels = labels_M.argmax(axis=1)
    return labels


def labels_constrained(X, centers, tau_h, size_max, distances):

    # Compute squared Euclidean distances
    D = pairwise_distances(X, centers, metric='sqeuclidean')

    # Validate tau_h
    n_C = centers.shape[0]
    if len(tau_h) != n_C:
        raise ValueError("Length of tau_h must equal number of clusters")
    if np.any(tau_h < 0) or np.sum(tau_h) > X.shape[0]:
        raise ValueError("Invalid tau_h: negative values or sum exceeds number of points")

    # Setup and solve minimum cost flow problem
    edges, costs, capacities, supplies, n_C, n_X = minimum_cost_flow_problem_graph(X, centers, D, tau_h, size_max)
    labels = solve_min_cost_flow_graph(edges, costs, capacities, supplies, n_C, n_X)

    labels = labels.astype(np.int32)

    # Compute squared distances to assigned clusters
    distances[:] = D[np.arange(D.shape[0]), labels]
    inertia = distances.sum()

    return labels, inertia


def kmeans_constrained_single(X, n_clusters, tau_h=None, size_max=None,
                              max_iter=400, init='k-means++',
                              verbose=False, x_squared_norms=None,
                              random_state=None, tol=1e-4):
    if len(X) == 0:
        return [], []

    def squared_norm(x):
        return np.sum(x ** 2)

    random_state = check_random_state(random_state)
    n_samples = X.shape[0]
    distances = np.zeros(shape=(n_samples,), dtype=X.dtype)

    # Validate tau_h
    if tau_h is None:
        tau_h = np.zeros(n_clusters, dtype=np.int32)
    else:
        tau_h = np.asarray(tau_h, dtype=np.int32)
        if len(tau_h) != n_clusters:
            raise ValueError("Length of tau_h must equal n_clusters")
        if np.any(tau_h < 0):
            raise ValueError("tau_h must contain non-negative values")
        if np.sum(tau_h) > n_samples:
            raise ValueError("Sum of tau_h cannot exceed number of samples")

    # Validate size_max
    if size_max is None:
        size_max = n_samples
    if size_max < np.max(tau_h):
        raise ValueError("size_max must be at least as large as the maximum tau_h")
    if size_max * n_clusters < n_samples:
        raise ValueError("size_max * n_clusters must be at least n_samples")

    # Initialize centers
    if init == 'k-means++':
        # Simplified k-means++ initialization
        centers = np.empty((n_clusters, X.shape[1]), dtype=X.dtype)
        centers[0] = X[random_state.randint(n_samples)]
        for i in range(1, n_clusters):
            D2 = pairwise_distances(X, centers[:i], metric='sqeuclidean').min(axis=1)
            probs = D2 / D2.sum()
            cumprobs = probs.cumsum()
            r = random_state.rand()
            centers[i] = X[np.searchsorted(cumprobs, r)]
    else:
        centers = np.array(random.sample(X.tolist(), n_clusters))

    best_labels, best_inertia, best_centers = None, None, None

    for i in range(max_iter):
        centers_old = centers.copy()

        # E-step: Assign labels using constrained clustering
        labels, inertia = labels_constrained(X, centers, tau_h, size_max, distances=distances)

        if verbose:
            print("Iteration %2d, inertia %.3f" % (i, inertia))

        # Update best solution
        if best_inertia is None or inertia < best_inertia:
            best_labels = labels.copy()
            best_centers = centers.copy()
            best_inertia = inertia

        # M-step: Update centers
        for j in range(n_clusters):
            mask = labels == j
            if mask.sum() > 0:
                centers[j] = np.mean(X[mask], axis=0)

        # Check convergence
        center_shift_total = squared_norm(centers_old - centers)
        if center_shift_total <= tol:
            if verbose:
                print("Converged at iteration %d: "
                      "center shift %e within tolerance %e"
                      % (i, center_shift_total, tol))
            break

    if center_shift_total > 0:
        # Rerun E-step to ensure labels match final centers
        best_labels, best_inertia = labels_constrained(X, centers, tau_h, size_max, distances=distances)

    return best_labels, best_inertia, best_centers, i + 1
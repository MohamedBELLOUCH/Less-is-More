import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.spatial import Voronoi, voronoi_plot_2d
from sklearn.metrics.pairwise import euclidean_distances
from constrained_clustering import kmeans_constrained_single



colors = [
    "red", "blue", "green", "orange", "purple", "pink", "brown", "yellow",
    "black", "gray", "cyan", "magenta", "lime", "teal", "navy",
    "maroon", "olive", "coral", "gold", "salmon", "violet", "indigo", "turquoise",
    "chocolate", "crimson", "khaki", "orchid", "plum", "tan", "beige", "azure",
    "ivory", "lavender", "mintcream", "oldlace", "seashell", "sienna", "slateblue", "tomato"
]


def matrix_representation(k, n, m):
    digits = []
    while k > 0:
        digits.append(k % m)
        k //= m
    l = digits + [0]*(n-len(digits))
    c = np.zeros((n, m))
    for i in range(len(l)):
        c[i][l[i]] = 1
    return c


def clustering_strategy(N):
    k = int(N/3) + (N % 3 >= 1)
    constraints = []
    if k > 0:
        constraints = [min(N, 2 + (N % 3 == 0))]
    if k > 1:
        constraints.append(3 - (N % 3) * (2 - N % 3))
        constraints += [3] * (k - 2)
    return k, constraints


def uniform_AP_placement(N, window):
    xmin, xmax, ymin, ymax = window

    return np.random.uniform(
        low=(xmin, ymin),
        high=(xmax, ymax),
        size=(N, 2)
    ) 

def place_rectangle(side1, side2, a, b):
    """
    To place the operation regions of the STAs
    """
    side1 = min(side1, a)
    side2 = min(side2, b)
    x = np.random.uniform(0, a - side1)
    y = np.random.uniform(0, b - side2)
    return (x, y, side1, side2)


def update_closest_APs(stas, aps, t):
    """
    As the network is dynamic, the function updates the closest APs of the STAs
    It takes a list of objects from the STA class, and a list of AP objects from the AP class
    """
    if not stas:
        return
    if not aps:
        for sta in stas:
            sta.update_closest_AP(None)
        return
    closest_APs = np.zeros(len(stas))
    distances = euclidean_distances([sta.get_position(t) for sta in stas],
                                    [ap.position for ap in aps])
    closest_APs = np.argmin(distances, axis = 1)
    for i in range(len(stas)):
        stas[i].update_closest_AP(aps[closest_APs[i]])


def partitioning_APs(active_APs, max_aps=3):
    """
    To partition given lists of (active) AP objects based on the clustering strategy
    """
    if not active_APs:
        return []
    if len(active_APs) <= max_aps:
        return [list(active_APs)]
    APs_coordinates = np.array([ap.position for ap in active_APs])
    if max_aps == 3:
        number_of_clusters, constraints = clustering_strategy(len(active_APs))
    else:
        number_of_clusters = (len(active_APs) + max_aps - 1) // max_aps
        base, extra = divmod(len(active_APs), number_of_clusters)
        constraints = [base + (i < extra) for i in range(number_of_clusters)]
    clustering = kmeans_constrained_single(APs_coordinates,
                                     number_of_clusters,
                                     constraints)[0]
    APs_subsets = [[active_APs[i] for i in range(len(active_APs)) 
                    if clustering[i] == j] for j in range(number_of_clusters)]
    return APs_subsets


def partitioning_stas(stas, aps_subsets):
    """
    To apply the clustering rule relative to the STAs:
    A STA belongs to the cluster that contains the closest AP to it
    """
    STAs_subsets = [[] for _ in range(len(aps_subsets))]
    for sta in stas:
        for j in range(len(aps_subsets)):
            if sta.closest_AP in aps_subsets[j]:
                STAs_subsets[j].append(sta)
                break
    return STAs_subsets


def plot_network(stas, aps, t, xlim=200, ylim=200, figsize=(6.5, 6)):
    """
    Visualize the state of a WLAN at time t.
    """

    fig, ax = plt.subplots(figsize=figsize)

    X = np.array([ap.position for ap in aps if ap.is_active(t)])

    min_size, max_size = clustering_strategy(X.shape[0])
    clusters = kmeans_constrained_single(X, min_size, max_size)[0]

    vor = Voronoi(X)

    voronoi_plot_2d(
        vor,
        ax=ax,
        show_points=False,
        show_vertices=False,
        line_width=0.8
    )

    for i in range(len(clusters)):
        ax.scatter(
            X[clusters == i, 0],
            X[clusters == i, 1],
            color=colors[i % len(colors)],
            marker="X",
            s=40
        )
    
    active_stas = [sta for sta in stas if sta.is_active(t)]

    plotted_rect = False

    for sta in active_stas:

        plotted_rect = True
        pos = sta.get_position(t)
        ax.scatter(
            pos[0],
            pos[1],
            c='blue',
            s=5,
            label=f'STA {sta.sta_id}' if t == 0 else ""
        )
        

        if sta.get_current_ap(t):
            plt.plot([pos[0], sta.get_current_ap(t).position[0]], 
                     [pos[1], sta.get_current_ap(t).position[1]], 
                     color = 'black', alpha = .9)

    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.set_title(f"Network at time {t:.2f}s")

    return len(active_stas), 


def plot_network(stas, aps, t, xlim=50, ylim=50, figsize=(6.5, 6), show_regions=False):
    """
    Visualize the state of a WLAN at time t.
    """

    fig, ax = plt.subplots(figsize=figsize)

    active_aps = [ap for ap in aps if ap.is_active(t)]

    X = np.array([ap.position for ap in active_aps])
    
    clusters = np.zeros(len(active_aps))
    for i in range(len(active_aps)):
        k = 0
        k = len([j for j in active_aps[i].cluster_membership_history if j <= int(t/.01)]) - 1
        clusters[i] = active_aps[i].cluster_membership_history[k]

    vor = Voronoi(X)

    voronoi_plot_2d(
        vor,
        ax=ax,
        show_points=False,
        show_vertices=False,
        line_width=0.8
    )

    for i in range(len(clusters)):
        ax.scatter(
            X[clusters == i, 0],
            X[clusters == i, 1],
            color=colors[i % len(colors)],
            marker="X",
            s=40,
            zorder = 2
        )
    
    active_stas = [sta for sta in stas if sta.is_active(t)]

    if show_regions:
        for sta in active_stas:
            xmin, xmax, ymin, ymax = sta.area
            ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                   fill=False, edgecolor='blue', linestyle='--', alpha=.5))

    plotted_rect = False

    for sta in active_stas:

        plotted_rect = True
        pos = sta.get_position(t)
        ax.scatter(
            pos[0],
            pos[1],
            c='blue',
            s=5,
            label=f'STA {sta.sta_id}' if t == 0 else ""
        )
        
        if sta.get_current_ap(t):
            plt.plot([pos[0], sta.get_current_ap(t).position[0]], 
                     [pos[1], sta.get_current_ap(t).position[1]], 
                     color = 'black', alpha = .9)

    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.set_title(f"Network at time {t:.2f}s")


def basic_association_decision(stas, aps, t):
    """Associate each active STA with the AP having the highest received RSSI."""
    if not stas:
        return
    if not aps:
        for sta in stas:
            sta.assign_to_ap(None, t)
        return
    for sta in stas:
        position = sta.get_position(t)
        best_ap = max(aps, key=lambda ap: ap.calculate_rssi(position))
        sta.assign_to_ap(best_ap, t)

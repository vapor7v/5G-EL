"""
Baseline algorithms for PCI and TAC assignment.

Includes:
- Greedy coloring with DSatur (Degree of Saturation)
- Geographic TAC clustering with K-means
- Supervised learning baseline with enhanced features
"""

from typing import Tuple, Optional, Callable, List
import numpy as np
import networkx as nx
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans


def greedy_color_pci(
    positions: np.ndarray,
    G: nx.Graph,
    pci_max: int = 504
) -> np.ndarray:
    """
    Assign PCIs using greedy coloring ordered by degree.
    
    Nodes with higher degree (more neighbors) are assigned first,
    ensuring they get lower PCI values and reducing collision probability.
    
    Args:
        positions: Cell positions array
        G: Interference graph
        pci_max: Maximum PCI value
        
    Returns:
        Array of PCI assignments for each cell
    """
    n = len(positions)
    nodes = sorted(G.nodes(), key=lambda x: G.degree(x), reverse=True)
    pci = np.full(n, -1, dtype=int)
    
    for u in nodes:
        used = {pci[v] for v in G.neighbors(u) if pci[v] >= 0}
        for candidate in range(pci_max):
            if candidate not in used:
                pci[u] = candidate
                break
    
    return pci


def dsatur_color_pci(
    positions: np.ndarray,
    G: nx.Graph,
    pci_max: int = 504
) -> np.ndarray:
    """
    Assign PCIs using DSatur (Degree of Saturation) algorithm.
    
    DSatur is more sophisticated than simple greedy coloring:
    - Saturation degree = number of different colors in neighbors
    - Next node = highest saturation degree (ties broken by degree)
    
    This often produces better colorings than simple greedy.
    
    Args:
        positions: Cell positions array
        G: Interference graph
        pci_max: Maximum PCI value
        
    Returns:
        Array of PCI assignments for each cell
    """
    n = len(positions)
    pci = np.full(n, -1, dtype=int)
    saturation = np.zeros(n, dtype=int)  # Number of different colors in neighbors
    degree = np.array([G.degree(u) for u in range(n)])
    colored = np.zeros(n, dtype=bool)
    
    for _ in range(n):
        # Select uncolored node with highest saturation (tie-break by degree)
        uncolored = np.where(~colored)[0]
        
        # Create priority: (saturation, degree) for uncolored nodes
        priorities = [(saturation[u], degree[u], u) for u in uncolored]
        priorities.sort(reverse=True)
        
        u = priorities[0][2]
        
        # Find lowest available color
        used = {pci[v] for v in G.neighbors(u) if pci[v] >= 0}
        for candidate in range(pci_max):
            if candidate not in used:
                pci[u] = candidate
                break
        
        colored[u] = True
        
        # Update saturation of uncolored neighbors
        for v in G.neighbors(u):
            if not colored[v]:
                neighbor_colors = {pci[w] for w in G.neighbors(v) if pci[w] >= 0}
                saturation[v] = len(neighbor_colors)
    
    return pci


def balanced_tac_assignment(
    positions: np.ndarray,
    G: nx.Graph,
    tac_max: int = 8
) -> np.ndarray:
    """
    Assign TACs with round-robin balancing by degree.
    
    High-degree nodes are distributed across TACs first to ensure
    balanced load distribution.
    
    Args:
        positions: Cell positions array
        G: Interference graph
        tac_max: Number of TAC values
        
    Returns:
        Array of TAC assignments for each cell
    """
    n = len(positions)
    nodes = sorted(range(n), key=lambda x: G.degree(x), reverse=True)
    tac = np.zeros(n, dtype=int)
    counts = [0] * tac_max
    
    for u in nodes:
        t = int(np.argmin(counts))
        tac[u] = t
        counts[t] += 1
    
    return tac


def geographic_tac_clustering(
    positions: np.ndarray,
    tac_max: int = 8,
    random_state: int = 42
) -> np.ndarray:
    """
    Assign TACs using geographic K-means clustering.
    
    Creates spatially coherent TAC zones, which is preferable for
    mobility management (handovers within same TAC don't require updates).
    
    Args:
        positions: Cell positions array
        tac_max: Number of TAC clusters
        random_state: Random seed for K-means
        
    Returns:
        Array of TAC assignments for each cell
    """
    n = len(positions)
    
    if n <= tac_max:
        # Not enough cells for clustering
        return np.arange(n) % tac_max
    
    kmeans = KMeans(n_clusters=tac_max, random_state=random_state, n_init=10)
    tac = kmeans.fit_predict(positions)
    
    return tac.astype(int)


def hybrid_tac_assignment(
    positions: np.ndarray,
    G: nx.Graph,
    tac_max: int = 8,
    random_state: int = 42,
    geographic_weight: float = 0.7
) -> np.ndarray:
    """
    Hybrid TAC assignment combining geographic clustering with load balancing.
    
    Args:
        positions: Cell positions array
        G: Interference graph
        tac_max: Number of TAC values
        random_state: Random seed
        geographic_weight: Weight for geographic clustering (0=balanced, 1=geographic)
        
    Returns:
        Array of TAC assignments for each cell
    """
    n = len(positions)
    
    # Get geographic clustering
    geo_tac = geographic_tac_clustering(positions, tac_max, random_state)
    
    # Get balanced assignment
    balanced = balanced_tac_assignment(positions, G, tac_max)
    
    # Simple blend: prefer geographic unless it creates severe imbalance
    final_tac = geo_tac.copy()
    
    # Check balance
    geo_counts = np.bincount(geo_tac, minlength=tac_max)
    if np.max(geo_counts) > 2 * np.min(geo_counts) + 2:
        # Geographic creates imbalance, use hybrid approach
        # Move some cells from overloaded TACs to underloaded ones
        target_count = n // tac_max
        
        for tac_id in range(tac_max):
            while geo_counts[tac_id] > target_count + 1:
                # Find a cell in this TAC and move to underloaded TAC
                cells_in_tac = np.where(final_tac == tac_id)[0]
                underloaded = np.argmin(geo_counts)
                
                # Move the cell furthest from its TAC center
                if len(cells_in_tac) > 0:
                    cell_to_move = cells_in_tac[0]
                    final_tac[cell_to_move] = underloaded
                    geo_counts[tac_id] -= 1
                    geo_counts[underloaded] += 1
                else:
                    break
    
    return final_tac


def extract_node_features(
    positions: np.ndarray,
    G: nx.Graph,
    u: int
) -> List[float]:
    """
    Extract features for a single node for ML-based prediction.
    
    Features:
    - Position (x, y)
    - Node degree
    - Average neighbor position
    - Average neighbor degree
    - Clustering coefficient
    - Eccentricity approximation (max distance to neighbors)
    """
    x, y = positions[u]
    deg = G.degree(u)
    neigh = list(G.neighbors(u))
    
    if len(neigh) > 0:
        nx_mean = float(np.mean(positions[neigh, 0]))
        ny_mean = float(np.mean(positions[neigh, 1]))
        ndeg_mean = float(np.mean([G.degree(v) for v in neigh]))
        ndeg_std = float(np.std([G.degree(v) for v in neigh]))
        
        # Distance to neighbors
        dists = [np.linalg.norm(positions[u] - positions[v]) for v in neigh]
        max_dist = float(np.max(dists))
        mean_dist = float(np.mean(dists))
    else:
        nx_mean, ny_mean = x, y
        ndeg_mean, ndeg_std = 0.0, 0.0
        max_dist, mean_dist = 0.0, 0.0
    
    # Clustering coefficient
    try:
        clustering = nx.clustering(G, u)
    except:
        clustering = 0.0
    
    return [
        x, y, 
        float(deg), 
        nx_mean, ny_mean, 
        ndeg_mean, ndeg_std,
        max_dist, mean_dist,
        float(clustering)
    ]


def train_supervised_baseline(
    generator_fn: Callable,
    n_samples: int = 200,
    pci_classes: int = 50,
    random_state: int = 42,
    progress_callback: Optional[Callable[[float], None]] = None,
    use_gradient_boosting: bool = False
) -> RandomForestClassifier:
    """
    Train a supervised model to predict PCI from node features.
    
    Uses DSatur-generated labels as training targets.
    
    Args:
        generator_fn: Function returning (positions, G) tuples
        n_samples: Number of training samples to generate
        pci_classes: Number of PCI classes (for compression)
        random_state: Random seed
        progress_callback: Optional callback for progress updates
        use_gradient_boosting: Use GradientBoosting instead of RandomForest
        
    Returns:
        Trained classifier
    """
    X_list = []
    y_list = []
    
    for i in range(n_samples):
        positions, G = generator_fn()
        n = len(positions)
        
        # Use DSatur for better labels (instead of simple greedy)
        pci = dsatur_color_pci(positions, G, pci_max=pci_classes)
        
        for u in range(n):
            features = extract_node_features(positions, G, u)
            X_list.append(features)
            y_list.append(int(pci[u]))
        
        if progress_callback is not None:
            try:
                frac = (i + 1) / float(n_samples) * 0.9
                progress_callback(min(1.0, frac))
            except:
                pass
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    if use_gradient_boosting:
        clf = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=random_state
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            random_state=random_state,
            n_jobs=-1
        )
    
    clf.fit(X, y)
    
    if progress_callback is not None:
        try:
            progress_callback(1.0)
        except:
            pass
    
    return clf


def predict_with_supervised(
    clf: RandomForestClassifier,
    positions: np.ndarray,
    G: nx.Graph
) -> np.ndarray:
    """
    Predict PCI assignments using a trained classifier.
    
    Args:
        clf: Trained classifier
        positions: Cell positions
        G: Interference graph
        
    Returns:
        Array of predicted PCI values
    """
    n = len(positions)
    X = []
    
    for u in range(n):
        features = extract_node_features(positions, G, u)
        X.append(features)
    
    X = np.array(X)
    pred = clf.predict(X)
    
    return pred.astype(int)


def refine_pci_assignment(
    pci: np.ndarray,
    G: nx.Graph,
    pci_max: int = 504
) -> np.ndarray:
    """
    Refine a PCI assignment to eliminate collisions.
    
    Post-processes any assignment (e.g., from ML) to ensure
    no adjacent cells share the same PCI.
    
    Args:
        pci: Initial PCI assignment
        G: Interference graph
        pci_max: Maximum PCI value
        
    Returns:
        Refined PCI assignment with no collisions (if possible)
    """
    refined = pci.copy()
    
    # Iterate until no improvements
    max_iterations = 100
    for _ in range(max_iterations):
        improved = False
        
        for u, v in G.edges():
            if refined[u] == refined[v]:
                # Collision found - change u to available PCI
                used = {refined[w] for w in G.neighbors(u)}
                for candidate in range(pci_max):
                    if candidate not in used:
                        refined[u] = candidate
                        improved = True
                        break
        
        if not improved:
            break
    
    return refined

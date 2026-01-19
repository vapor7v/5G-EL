"""
Utility functions for AI PCI TAC Planner.
Shared functions for cell generation, graph building, and cost computation.
"""

from typing import Tuple, List, Dict, Any, Optional, Callable
import numpy as np
import networkx as nx
from functools import lru_cache
from dataclasses import dataclass

from config import NetworkConfig, CostWeights


# Type aliases
Chromosome = np.ndarray
Positions = np.ndarray


@dataclass
class CostResult:
    """Result of cost computation with detailed breakdown."""
    total_cost: float
    pci_collisions: int
    pci_mod3_collisions: int  # PSS collisions
    tac_overlaps: int
    tac_variance: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_cost': self.total_cost,
            'pci_collisions': self.pci_collisions,
            'pci_mod3_collisions': self.pci_mod3_collisions,
            'tac_overlaps': self.tac_overlaps,
            'tac_variance': self.tac_variance
        }


def generate_cells(
    n: int,
    area: int,
    radius: int,
    seed: Optional[int] = None
) -> Positions:
    """
    Generate random cell positions within a square area.
    
    Args:
        n: Number of cells to generate
        area: Side length of the square area (meters)
        radius: Cell coverage radius (used for margin)
        seed: Random seed for reproducibility
        
    Returns:
        Array of shape (n, 2) with (x, y) coordinates
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Keep cells away from boundaries by radius margin
    margin = min(radius, area // 4)
    xs = np.random.uniform(margin, area - margin, n)
    ys = np.random.uniform(margin, area - margin, n)
    return np.column_stack([xs, ys])


def build_interference_graph(
    positions: Positions,
    radius: int,
    overlap_factor: float = 0.98
) -> nx.Graph:
    """
    Build an interference graph where edges connect overlapping cells.
    
    Args:
        positions: Cell positions array of shape (n, 2)
        radius: Cell coverage radius
        overlap_factor: Factor to determine overlap threshold (default 0.98)
        
    Returns:
        NetworkX graph with nodes as cell IDs and edges as interference links
    """
    n = len(positions)
    G = nx.Graph()
    
    # Add nodes with position attributes
    for i in range(n):
        G.add_node(i, pos=tuple(positions[i]))
    
    # Add edges for overlapping cells (distance <= 2*radius * factor)
    threshold = 2 * radius * overlap_factor
    
    # Vectorized distance computation for efficiency
    for i in range(n):
        # Compute distances from cell i to all cells j > i
        diffs = positions[i+1:] - positions[i]
        distances = np.sqrt(np.sum(diffs**2, axis=1))
        
        # Find overlapping cells
        overlapping = np.where(distances <= threshold)[0]
        for idx in overlapping:
            G.add_edge(i, i + 1 + idx)
    
    return G


def compute_cost(
    chrom: Chromosome,
    positions: Positions,
    G: nx.Graph,
    pci_max: int,
    tac_max: int,
    weights: Optional[CostWeights] = None
) -> CostResult:
    """
    Compute the cost/fitness of a chromosome.
    
    Cost components:
    - PCI collisions: Adjacent cells with same PCI
    - PSS (mod-3) collisions: Adjacent cells with PCI % 3 == same (5G NR)
    - TAC overlaps: Adjacent cells in same TAC
    - TAC variance: Imbalance in TAC distribution
    
    Args:
        chrom: Chromosome array [PCI_0..PCI_n-1, TAC_0..TAC_n-1]
        positions: Cell positions (used for reference)
        G: Interference graph
        pci_max: Maximum PCI value
        tac_max: Number of TAC values
        weights: Cost weights (uses defaults if None)
        
    Returns:
        CostResult with detailed breakdown
    """
    if weights is None:
        weights = CostWeights()
    
    n = len(positions)
    pci = chrom[:n].astype(int)
    tac = chrom[n:].astype(int)
    
    # Get edge arrays for vectorized computation
    edges = np.array(list(G.edges()))
    
    if len(edges) == 0:
        # No edges = no collisions possible
        counts = np.bincount(tac, minlength=tac_max)
        variance = float(np.var(counts))
        return CostResult(
            total_cost=weights.gamma * variance,
            pci_collisions=0,
            pci_mod3_collisions=0,
            tac_overlaps=0,
            tac_variance=variance
        )
    
    u_nodes = edges[:, 0]
    v_nodes = edges[:, 1]
    
    # Vectorized collision detection
    pci_collisions = int(np.sum(pci[u_nodes] == pci[v_nodes]))
    pci_mod3_collisions = int(np.sum(
        (pci[u_nodes] % 3) == (pci[v_nodes] % 3)
    )) - pci_collisions  # Exclude exact matches already counted
    tac_overlaps = int(np.sum(tac[u_nodes] == tac[v_nodes]))
    
    # TAC distribution variance
    counts = np.bincount(tac, minlength=tac_max)
    variance = float(np.var(counts))
    
    # Total cost
    total = (
        weights.alpha * pci_collisions +
        weights.delta * pci_mod3_collisions +
        weights.beta * tac_overlaps +
        weights.gamma * variance
    )
    
    return CostResult(
        total_cost=total,
        pci_collisions=pci_collisions,
        pci_mod3_collisions=pci_mod3_collisions,
        tac_overlaps=tac_overlaps,
        tac_variance=variance
    )


def compute_metrics(
    chrom: Chromosome,
    positions: Positions,
    G: nx.Graph,
    pci_max: int,
    tac_max: int,
    weights: Optional[CostWeights] = None
) -> Dict[str, Any]:
    """
    Compute detailed metrics for a chromosome including per-cell statistics.
    
    Args:
        chrom: Chromosome array
        positions: Cell positions
        G: Interference graph
        pci_max: Maximum PCI value
        tac_max: Number of TAC values
        weights: Cost weights
        
    Returns:
        Dictionary with comprehensive metrics
    """
    n = len(positions)
    pci = chrom[:n].astype(int)
    tac = chrom[n:].astype(int)
    
    cost_result = compute_cost(chrom, positions, G, pci_max, tac_max, weights)
    
    # Per-cell statistics
    per_cell = []
    pair_collisions = []
    
    for u in range(n):
        neighbors = list(G.neighbors(u))
        deg = len(neighbors)
        pci_coll = sum(1 for v in neighbors if pci[u] == pci[v])
        mod3_coll = sum(1 for v in neighbors if (pci[u] % 3) == (pci[v] % 3) and pci[u] != pci[v])
        tac_same = sum(1 for v in neighbors if tac[u] == tac[v])
        
        per_cell.append({
            'cell_id': u,
            'x': float(positions[u, 0]),
            'y': float(positions[u, 1]),
            'degree': deg,
            'PCI': int(pci[u]),
            'TAC': int(tac[u]),
            'pci_collisions': pci_coll,
            'mod3_collisions': mod3_coll,
            'tac_same_neighbors': tac_same
        })
        
        # Track collision pairs
        for v in neighbors:
            if pci[u] == pci[v] and u < v:
                pair_collisions.append((u, v, int(pci[u])))
    
    # Neighbor diversity (fraction of neighbors with different PCI)
    neighbor_diversity = []
    for u in range(n):
        neighbors = list(G.neighbors(u))
        if len(neighbors) == 0:
            neighbor_diversity.append(1.0)
        else:
            diff = sum(1 for v in neighbors if pci[v] != pci[u])
            neighbor_diversity.append(diff / len(neighbors))
    
    # TAC distribution
    tac_counts = np.bincount(tac, minlength=tac_max).tolist()
    
    return {
        **cost_result.to_dict(),
        'per_cell': per_cell,
        'pair_collisions': pair_collisions,
        'tac_counts': tac_counts,
        'neighbor_diversity': neighbor_diversity,
        'avg_neighbor_diversity': float(np.mean(neighbor_diversity))
    }


def random_chromosome(n: int, pci_max: int, tac_max: int) -> Chromosome:
    """Generate a random chromosome."""
    pci = np.random.randint(0, pci_max, size=n)
    tac = np.random.randint(0, tac_max, size=n)
    return np.concatenate([pci, tac])


def local_search_refinement(
    chrom: Chromosome,
    positions: Positions,
    G: nx.Graph,
    pci_max: int,
    tac_max: int,
    weights: Optional[CostWeights] = None,
    max_iterations: int = 100
) -> Tuple[Chromosome, float]:
    """
    Apply local search (hill climbing) to refine a solution.
    
    Tries swapping PCIs between neighbors to reduce collisions.
    
    Args:
        chrom: Initial chromosome
        positions: Cell positions
        G: Interference graph
        pci_max: Maximum PCI value
        tac_max: Number of TAC values
        weights: Cost weights
        max_iterations: Maximum number of improvement iterations
        
    Returns:
        Tuple of (improved_chromosome, final_cost)
    """
    best = chrom.copy()
    best_cost = compute_cost(best, positions, G, pci_max, tac_max, weights).total_cost
    n = len(positions)
    
    for _ in range(max_iterations):
        improved = False
        
        # Try to fix PCI collisions
        for u, v in G.edges():
            pci_u, pci_v = int(best[u]), int(best[v])
            if pci_u == pci_v:
                # Find a better PCI for node u
                neighbor_pcis = {int(best[w]) for w in G.neighbors(u)}
                for candidate in range(pci_max):
                    if candidate not in neighbor_pcis:
                        trial = best.copy()
                        trial[u] = candidate
                        trial_cost = compute_cost(trial, positions, G, pci_max, tac_max, weights).total_cost
                        if trial_cost < best_cost:
                            best = trial
                            best_cost = trial_cost
                            improved = True
                            break
        
        if not improved:
            break
    
    return best, best_cost

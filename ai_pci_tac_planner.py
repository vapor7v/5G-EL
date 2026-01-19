#!/usr/bin/env python3
"""
AI-based PCI and TAC Planning using an Enhanced Genetic Algorithm.

This module implements a genetic algorithm with:
- Elitism (preserve best individuals)
- Adaptive mutation (reduces as population converges)
- Separate crossover for PCI and TAC
- Local search refinement post-GA
- PSS (mod-3) collision avoidance for 5G NR

Usage:
    python ai_pci_tac_planner.py
    python ai_pci_tac_planner.py --preset medium
    python ai_pci_tac_planner.py --n_cells 50 --generations 200

Requirements: numpy, matplotlib, networkx, pandas
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import networkx as nx
import random
import os
import pandas as pd
import argparse
from typing import List, Tuple, Optional, Callable
import logging

from config import PlannerConfig, NetworkConfig, GAConfig, CostWeights, get_preset, PRESETS
from utils import (
    generate_cells, build_interference_graph, compute_cost, compute_metrics,
    random_chromosome, local_search_refinement, CostResult, Chromosome, Positions
)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the logger."""
    logger = logging.getLogger("pci_tac_planner")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper()))
    return logger


# ---------- Genetic Algorithm Components ----------

def tournament_selection(
    pop: List[Chromosome],
    scores: List[float],
    k: int = 3
) -> Chromosome:
    """Select an individual using tournament selection."""
    selected_idx = random.sample(range(len(pop)), k)
    best = min(selected_idx, key=lambda i: scores[i])
    return pop[best].copy()


def two_point_crossover_separate(
    parent1: Chromosome,
    parent2: Chromosome,
    n: int
) -> Tuple[Chromosome, Chromosome]:
    """
    Apply two-point crossover separately to PCI and TAC portions.
    
    This preserves the structure of each component better than
    a single crossover across the entire chromosome.
    """
    child1 = parent1.copy()
    child2 = parent2.copy()
    
    # Crossover PCI portion
    if n >= 4:
        p1 = random.randint(1, n - 3)
        p2 = random.randint(p1 + 1, n - 2)
        child1[p1:p2] = parent2[p1:p2]
        child2[p1:p2] = parent1[p1:p2]
    
    # Crossover TAC portion
    if n >= 4:
        p1 = random.randint(n + 1, 2*n - 3)
        p2 = random.randint(p1 + 1, 2*n - 2)
        child1[p1:p2] = parent2[p1:p2]
        child2[p1:p2] = parent1[p1:p2]
    
    return child1, child2


def mutate_adaptive(
    chrom: Chromosome,
    n: int,
    pci_max: int,
    tac_max: int,
    base_rate: float,
    convergence_factor: float
) -> Chromosome:
    """
    Apply adaptive mutation that decreases as population converges.
    
    Args:
        chrom: Chromosome to mutate
        n: Number of cells
        pci_max: Maximum PCI value
        tac_max: Maximum TAC value
        base_rate: Base mutation rate
        convergence_factor: Factor 0-1 indicating convergence (higher = more converged)
    """
    # Reduce mutation rate as we converge (but keep minimum of 0.02)
    effective_rate = max(0.02, base_rate * (1 - 0.7 * convergence_factor))
    
    pci_part = chrom[:n].astype(int).copy()
    tac_part = chrom[n:].astype(int).copy()
    
    for i in range(n):
        # PCI mutation
        if random.random() < effective_rate:
            if random.random() < 0.5:
                # Small perturbation
                pci_part[i] = (pci_part[i] + np.random.randint(-5, 6)) % pci_max
            else:
                # Random reset
                pci_part[i] = np.random.randint(0, pci_max)
        
        # TAC mutation
        if random.random() < effective_rate:
            tac_part[i] = np.random.randint(0, tac_max)
    
    return np.concatenate([pci_part, tac_part])


def run_ga(
    positions: Positions,
    G: nx.Graph,
    config: PlannerConfig,
    logger: Optional[logging.Logger] = None,
    progress_callback: Optional[Callable[[float], None]] = None
) -> Tuple[Chromosome, List[float], List[dict]]:
    """
    Run the enhanced Genetic Algorithm.
    
    Features:
    - Elitism: Preserve top individuals
    - Adaptive mutation: Reduce mutation as convergence increases
    - Separate crossover for PCI and TAC
    
    Args:
        positions: Cell positions
        G: Interference graph
        config: Planner configuration
        logger: Optional logger for progress output
        progress_callback: Optional callback for progress updates (0.0 to 1.0)
        
    Returns:
        Tuple of (best_chromosome, best_scores_history, detailed_history)
    """
    ga = config.ga
    net = config.network
    weights = config.weights
    
    if ga.seed is not None:
        random.seed(ga.seed)
        np.random.seed(ga.seed)
    
    n = len(positions)
    elite_count = max(1, int(ga.pop_size * ga.elitism_rate))
    
    # Initialize population
    pop = [random_chromosome(n, net.pci_max, net.tac_max) for _ in range(ga.pop_size)]
    
    best_scores = []
    history = []
    best_individual = None
    best_score = float('inf')
    
    if logger:
        logger.info(f"GA started: pop={ga.pop_size}, gens={ga.generations}, elite={elite_count}")
    
    for gen in range(ga.generations):
        # Evaluate population
        scores = []
        for ind in pop:
            result = compute_cost(ind, positions, G, net.pci_max, net.tac_max, weights)
            scores.append(result.total_cost)
        
        # Sort by fitness
        sorted_indices = np.argsort(scores)
        
        # Update best
        if scores[sorted_indices[0]] < best_score:
            best_score = scores[sorted_indices[0]]
            best_individual = pop[sorted_indices[0]].copy()
            
            if logger:
                result = compute_cost(best_individual, positions, G, net.pci_max, net.tac_max, weights)
                logger.info(
                    f"Gen {gen:3d} | cost: {result.total_cost:.2f} | "
                    f"PCI_coll: {result.pci_collisions} | mod3: {result.pci_mod3_collisions} | "
                    f"TAC_ovl: {result.tac_overlaps}"
                )
        
        best_scores.append(best_score)
        
        # Calculate convergence factor (0 = diverse, 1 = converged)
        score_std = np.std(scores)
        convergence_factor = 1.0 / (1.0 + score_std / 10.0) if score_std > 0 else 1.0
        
        # Record history
        history.append({
            'generation': gen,
            'best_cost': best_score,
            'avg_cost': float(np.mean(scores)),
            'std_cost': float(score_std),
            'convergence': convergence_factor
        })
        
        # Progress callback
        if progress_callback:
            try:
                progress_callback((gen + 1) / ga.generations)
            except Exception:
                pass
        
        # Print progress (less frequent)
        if logger and (gen % 25 == 0 or gen == ga.generations - 1):
            result = compute_cost(best_individual, positions, G, net.pci_max, net.tac_max, weights)
            logger.info(
                f"Gen {gen:3d} | best: {result.total_cost:.2f} | "
                f"avg: {np.mean(scores):.2f} | conv: {convergence_factor:.2f}"
            )
        
        # Build next generation
        new_pop = []
        
        # Elitism: Keep best individuals
        for i in range(elite_count):
            new_pop.append(pop[sorted_indices[i]].copy())
        
        # Fill rest with offspring
        while len(new_pop) < ga.pop_size:
            parent1 = tournament_selection(pop, scores, ga.tournament_k)
            parent2 = tournament_selection(pop, scores, ga.tournament_k)
            
            if random.random() < ga.crossover_rate:
                child1, child2 = two_point_crossover_separate(parent1, parent2, n)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
            # Adaptive mutation
            if ga.adaptive_mutation:
                child1 = mutate_adaptive(child1, n, net.pci_max, net.tac_max, 
                                        ga.mutation_rate, convergence_factor)
                child2 = mutate_adaptive(child2, n, net.pci_max, net.tac_max,
                                        ga.mutation_rate, convergence_factor)
            else:
                child1 = mutate_adaptive(child1, n, net.pci_max, net.tac_max,
                                        ga.mutation_rate, 0.0)
                child2 = mutate_adaptive(child2, n, net.pci_max, net.tac_max,
                                        ga.mutation_rate, 0.0)
            
            new_pop.append(child1)
            if len(new_pop) < ga.pop_size:
                new_pop.append(child2)
        
        pop = new_pop
    
    return best_individual, best_scores, history


def plot_results(
    positions: Positions,
    best_pci: np.ndarray,
    best_tac: np.ndarray,
    best_scores: List[float],
    final_cost: float,
    pci_collisions: int,
    area_size: int,
    tac_max: int,
    out_dir: str
) -> None:
    """Generate and save visualization plots."""
    
    # PCI assignment plot
    fig, ax = plt.subplots(figsize=(10, 10))
    sc = ax.scatter(positions[:, 0], positions[:, 1], c=best_pci, 
                    cmap='tab20', s=200, edgecolors='k', linewidths=1.5)
    for i, (x, y) in enumerate(positions):
        ax.text(x, y, str(i), fontsize=8, ha='center', va='center', fontweight='bold')
    ax.set_title(f"PCI Assignment (cost={final_cost:.2f}, collisions={pci_collisions})", 
                 fontsize=14, fontweight='bold')
    ax.set_xlim(0, area_size)
    ax.set_ylim(0, area_size)
    ax.set_xlabel("X (meters)", fontsize=12)
    ax.set_ylabel("Y (meters)", fontsize=12)
    plt.colorbar(sc, ax=ax, label="PCI", fraction=0.046, pad=0.04)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pci_assignment.png"), dpi=200)
    plt.close(fig)
    
    # TAC assignment plot
    fig, ax = plt.subplots(figsize=(10, 10))
    sc = ax.scatter(positions[:, 0], positions[:, 1], c=best_tac,
                    cmap='tab10', s=200, edgecolors='k', linewidths=1.5)
    for i, (x, y) in enumerate(positions):
        ax.text(x, y, str(i), fontsize=8, ha='center', va='center', fontweight='bold')
    ax.set_title(f"TAC Assignment (TAC count={tac_max})", fontsize=14, fontweight='bold')
    ax.set_xlim(0, area_size)
    ax.set_ylim(0, area_size)
    ax.set_xlabel("X (meters)", fontsize=12)
    ax.set_ylabel("Y (meters)", fontsize=12)
    plt.colorbar(sc, ax=ax, label="TAC", fraction=0.046, pad=0.04)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tac_assignment.png"), dpi=200)
    plt.close(fig)
    
    # GA progress plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(best_scores, linewidth=2, color='#2E86AB')
    ax.fill_between(range(len(best_scores)), best_scores, alpha=0.3, color='#2E86AB')
    ax.set_xlabel("Generation", fontsize=12)
    ax.set_ylabel("Best Cost", fontsize=12)
    ax.set_title("GA Convergence", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ga_progress.png"), dpi=200)
    plt.close(fig)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='AI-based PCI & TAC Planner using Enhanced Genetic Algorithm',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
    python ai_pci_tac_planner.py --preset demo
    python ai_pci_tac_planner.py --n_cells 50 --generations 200
    python ai_pci_tac_planner.py --preset large --local-search
    
Available presets: {', '.join(PRESETS.keys())}
        """
    )
    
    # Preset selection
    parser.add_argument('--preset', type=str, choices=list(PRESETS.keys()),
                        help='Use a preset configuration')
    
    # Network parameters
    parser.add_argument('--n_cells', type=int, help='Number of cells')
    parser.add_argument('--area_size', type=int, help='Square area side (meters)')
    parser.add_argument('--cell_radius', type=int, help='Cell coverage radius (meters)')
    parser.add_argument('--pci_max', type=int, help='Number of PCI values')
    parser.add_argument('--tac_max', type=int, help='Number of distinct TACs')
    
    # GA parameters
    parser.add_argument('--pop_size', type=int, help='GA population size')
    parser.add_argument('--generations', type=int, help='Number of generations')
    parser.add_argument('--seed', type=int, help='Random seed')
    parser.add_argument('--no-adaptive', action='store_true', 
                        help='Disable adaptive mutation')
    parser.add_argument('--local-search', action='store_true',
                        help='Apply local search refinement after GA')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='sample_results',
                        help='Output directory for results')
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging level')
    
    args = parser.parse_args()
    
    # Build configuration
    if args.preset:
        config = get_preset(args.preset)
    else:
        config = PlannerConfig()
    
    # Override with command-line arguments
    if args.n_cells:
        config.network.n_cells = args.n_cells
    if args.area_size:
        config.network.area_size = args.area_size
    if args.cell_radius:
        config.network.cell_radius = args.cell_radius
    if args.pci_max:
        config.network.pci_max = args.pci_max
    if args.tac_max:
        config.network.tac_max = args.tac_max
    if args.pop_size:
        config.ga.pop_size = args.pop_size
    if args.generations:
        config.ga.generations = args.generations
    if args.seed is not None:
        config.ga.seed = args.seed
    if args.no_adaptive:
        config.ga.adaptive_mutation = False
    if args.output_dir:
        config.output_dir = args.output_dir
    config.log_level = args.log_level
    
    # Setup
    logger = setup_logging(config.log_level)
    out_dir = os.path.join(os.path.dirname(__file__), config.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("AI-based PCI & TAC Planner - Enhanced GA")
    logger.info("=" * 60)
    logger.info(f"Network: {config.network.n_cells} cells, {config.network.area_size}m area")
    logger.info(f"GA: pop={config.ga.pop_size}, gens={config.ga.generations}, "
                f"adaptive={'ON' if config.ga.adaptive_mutation else 'OFF'}")
    
    # Generate cells and build graph
    positions = generate_cells(
        config.network.n_cells,
        config.network.area_size,
        config.network.cell_radius,
        config.ga.seed
    )
    G = build_interference_graph(positions, config.network.cell_radius)
    
    logger.info(f"Generated {len(G.nodes())} cells, {len(G.edges())} interference links")
    
    # Run GA
    best_ind, best_scores, history = run_ga(positions, G, config, logger)
    
    # Apply local search if requested
    if args.local_search:
        logger.info("Applying local search refinement...")
        initial_cost = compute_cost(best_ind, positions, G, 
                                    config.network.pci_max, config.network.tac_max,
                                    config.weights).total_cost
        best_ind, refined_cost = local_search_refinement(
            best_ind, positions, G,
            config.network.pci_max, config.network.tac_max,
            config.weights
        )
        logger.info(f"Local search: {initial_cost:.2f} → {refined_cost:.2f}")
    
    # Final results
    n = len(positions)
    best_pci = best_ind[:n].astype(int)
    best_tac = best_ind[n:].astype(int)
    
    final_result = compute_cost(
        best_ind, positions, G,
        config.network.pci_max, config.network.tac_max,
        config.weights
    )
    
    logger.info("=" * 60)
    logger.info("FINAL RESULTS")
    logger.info("=" * 60)
    logger.info(f"Total cost: {final_result.total_cost:.3f}")
    logger.info(f"PCI collisions: {final_result.pci_collisions}")
    logger.info(f"PSS (mod-3) collisions: {final_result.pci_mod3_collisions}")
    logger.info(f"TAC overlaps: {final_result.tac_overlaps}")
    logger.info(f"TAC variance: {final_result.tac_variance:.3f}")
    
    # Save CSV
    df = pd.DataFrame({
        'cell_id': np.arange(n),
        'x': positions[:, 0],
        'y': positions[:, 1],
        'PCI': best_pci,
        'TAC': best_tac
    })
    csv_path = os.path.join(out_dir, "best_assignment.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved assignment to {csv_path}")
    
    # Generate plots
    plot_results(
        positions, best_pci, best_tac, best_scores,
        final_result.total_cost, final_result.pci_collisions,
        config.network.area_size, config.network.tac_max,
        out_dir
    )
    
    # Save summary
    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("AI-based PCI & TAC Planner - Results Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Cells: {n}\n")
        f.write(f"  Area: {config.network.area_size}m x {config.network.area_size}m\n")
        f.write(f"  Cell radius: {config.network.cell_radius}m\n")
        f.write(f"  PCI range: 0-{config.network.pci_max-1}\n")
        f.write(f"  TAC count: {config.network.tac_max}\n\n")
        f.write(f"GA Parameters:\n")
        f.write(f"  Population: {config.ga.pop_size}\n")
        f.write(f"  Generations: {config.ga.generations}\n")
        f.write(f"  Elitism rate: {config.ga.elitism_rate*100:.0f}%\n")
        f.write(f"  Adaptive mutation: {'ON' if config.ga.adaptive_mutation else 'OFF'}\n\n")
        f.write(f"Results:\n")
        f.write(f"  Total cost: {final_result.total_cost:.3f}\n")
        f.write(f"  PCI collisions: {final_result.pci_collisions}\n")
        f.write(f"  PSS (mod-3) collisions: {final_result.pci_mod3_collisions}\n")
        f.write(f"  TAC overlaps: {final_result.tac_overlaps}\n")
        f.write(f"  TAC variance: {final_result.tac_variance:.3f}\n")
    
    logger.info(f"Results saved to {out_dir}/")
    logger.info("Done!")


if __name__ == '__main__':
    main()

"""
Unit tests for AI PCI TAC Planner core functions.

Run with: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import networkx as nx

from config import NetworkConfig, GAConfig, CostWeights, PlannerConfig, get_preset, PRESETS
from utils import (
    generate_cells, build_interference_graph, compute_cost, compute_metrics,
    random_chromosome, local_search_refinement, CostResult
)
import baselines


class TestConfig:
    """Test configuration classes."""
    
    def test_network_config_defaults(self):
        config = NetworkConfig()
        assert config.n_cells == 36
        assert config.pci_max == 504
        assert config.tac_max == 8
    
    def test_network_config_validation(self):
        with pytest.raises(ValueError):
            NetworkConfig(n_cells=0)  # Invalid
        
        with pytest.raises(ValueError):
            NetworkConfig(pci_max=600)  # Exceeds 504
    
    def test_presets_exist(self):
        assert 'demo' in PRESETS
        assert 'small' in PRESETS
        assert 'medium' in PRESETS
        assert 'large' in PRESETS
    
    def test_get_preset(self):
        config = get_preset('demo')
        assert isinstance(config, PlannerConfig)
        assert config.network.n_cells == 20


class TestCellGeneration:
    """Test cell generation functions."""
    
    def test_generate_cells_shape(self):
        positions = generate_cells(20, 1000, 100, seed=42)
        assert positions.shape == (20, 2)
    
    def test_generate_cells_bounds(self):
        positions = generate_cells(50, 1000, 100, seed=42)
        assert np.all(positions >= 0)
        assert np.all(positions <= 1000)
    
    def test_generate_cells_reproducible(self):
        pos1 = generate_cells(20, 1000, 100, seed=42)
        pos2 = generate_cells(20, 1000, 100, seed=42)
        np.testing.assert_array_equal(pos1, pos2)
    
    def test_generate_cells_different_seeds(self):
        pos1 = generate_cells(20, 1000, 100, seed=42)
        pos2 = generate_cells(20, 1000, 100, seed=99)
        assert not np.allclose(pos1, pos2)


class TestInterferenceGraph:
    """Test interference graph construction."""
    
    def test_graph_nodes(self):
        positions = generate_cells(10, 1000, 100, seed=42)
        G = build_interference_graph(positions, 100)
        assert len(G.nodes()) == 10
    
    def test_graph_has_edges(self):
        # Dense network should have edges
        positions = generate_cells(20, 500, 150, seed=42)
        G = build_interference_graph(positions, 150)
        assert len(G.edges()) > 0
    
    def test_graph_sparse_network(self):
        # Very sparse network might have fewer edges
        positions = generate_cells(5, 5000, 50, seed=42)
        G = build_interference_graph(positions, 50)
        # Should still build without error
        assert len(G.nodes()) == 5
    
    def test_graph_node_positions(self):
        positions = generate_cells(10, 1000, 100, seed=42)
        G = build_interference_graph(positions, 100)
        for i in range(10):
            assert 'pos' in G.nodes[i]


class TestCostFunction:
    """Test cost computation."""
    
    def test_cost_result_type(self):
        positions = generate_cells(10, 500, 80, seed=42)
        G = build_interference_graph(positions, 80)
        chrom = random_chromosome(10, 504, 8)
        
        result = compute_cost(chrom, positions, G, 504, 8)
        assert isinstance(result, CostResult)
    
    def test_cost_no_collisions(self):
        # Create a simple network with perfect assignment
        positions = np.array([[0, 0], [500, 500]])  # Far apart
        G = build_interference_graph(positions, 50)  # No overlap
        
        chrom = np.array([0, 1, 0, 1])  # Different PCIs and TACs
        result = compute_cost(chrom, positions, G, 504, 8)
        
        assert result.pci_collisions == 0
    
    def test_cost_with_collision(self):
        # Create adjacent cells with same PCI
        positions = np.array([[100, 100], [150, 150]])  # Close together
        G = nx.Graph()
        G.add_nodes_from([0, 1])
        G.add_edge(0, 1)  # Force adjacency
        
        chrom = np.array([5, 5, 0, 1])  # Same PCI
        result = compute_cost(chrom, positions, G, 504, 8)
        
        assert result.pci_collisions == 1
    
    def test_cost_weights(self):
        positions = generate_cells(10, 500, 80, seed=42)
        G = build_interference_graph(positions, 80)
        chrom = random_chromosome(10, 504, 8)
        
        weights1 = CostWeights(alpha=10.0)
        weights2 = CostWeights(alpha=20.0)
        
        result1 = compute_cost(chrom, positions, G, 504, 8, weights1)
        result2 = compute_cost(chrom, positions, G, 504, 8, weights2)
        
        # Higher alpha should increase cost if there are collisions
        if result1.pci_collisions > 0:
            assert result2.total_cost >= result1.total_cost


class TestBaselines:
    """Test baseline algorithms."""
    
    def test_greedy_color(self):
        positions = generate_cells(20, 1000, 100, seed=42)
        G = build_interference_graph(positions, 100)
        
        pci = baselines.greedy_color_pci(positions, G, pci_max=504)
        
        assert len(pci) == 20
        assert np.all(pci >= 0)
        assert np.all(pci < 504)
    
    def test_greedy_no_adjacent_collision(self):
        positions = generate_cells(15, 800, 100, seed=42)
        G = build_interference_graph(positions, 100)
        
        pci = baselines.greedy_color_pci(positions, G, pci_max=504)
        
        # Check no adjacent cells have same PCI
        for u, v in G.edges():
            assert pci[u] != pci[v], f"Collision at edge ({u}, {v})"
    
    def test_dsatur_color(self):
        positions = generate_cells(20, 1000, 100, seed=42)
        G = build_interference_graph(positions, 100)
        
        pci = baselines.dsatur_color_pci(positions, G, pci_max=504)
        
        assert len(pci) == 20
        assert np.all(pci >= 0)
        assert np.all(pci < 504)
    
    def test_dsatur_no_adjacent_collision(self):
        positions = generate_cells(15, 800, 100, seed=42)
        G = build_interference_graph(positions, 100)
        
        pci = baselines.dsatur_color_pci(positions, G, pci_max=504)
        
        for u, v in G.edges():
            assert pci[u] != pci[v], f"Collision at edge ({u}, {v})"
    
    def test_balanced_tac(self):
        positions = generate_cells(24, 1000, 100, seed=42)
        G = build_interference_graph(positions, 100)
        
        tac = baselines.balanced_tac_assignment(positions, G, tac_max=8)
        
        assert len(tac) == 24
        assert np.all(tac >= 0)
        assert np.all(tac < 8)
        
        # Check rough balance (each TAC should have ~3 cells)
        counts = np.bincount(tac, minlength=8)
        assert np.max(counts) - np.min(counts) <= 2
    
    def test_geographic_tac(self):
        positions = generate_cells(20, 1000, 100, seed=42)
        
        tac = baselines.geographic_tac_clustering(positions, tac_max=4, random_state=42)
        
        assert len(tac) == 20
        assert np.all(tac >= 0)
        assert np.all(tac < 4)


class TestLocalSearch:
    """Test local search refinement."""
    
    def test_local_search_improves_or_maintains(self):
        positions = generate_cells(15, 600, 80, seed=42)
        G = build_interference_graph(positions, 80)
        
        # Start with random chromosome
        chrom = random_chromosome(15, 504, 8)
        initial_cost = compute_cost(chrom, positions, G, 504, 8).total_cost
        
        refined, final_cost = local_search_refinement(chrom, positions, G, 504, 8)
        
        assert final_cost <= initial_cost
    
    def test_local_search_returns_valid(self):
        positions = generate_cells(10, 500, 80, seed=42)
        G = build_interference_graph(positions, 80)
        chrom = random_chromosome(10, 504, 8)
        
        refined, _ = local_search_refinement(chrom, positions, G, 504, 8)
        
        assert len(refined) == 20  # 10 PCI + 10 TAC
        assert np.all(refined[:10] >= 0)
        assert np.all(refined[:10] < 504)


class TestMetrics:
    """Test metrics computation."""
    
    def test_compute_metrics_structure(self):
        positions = generate_cells(10, 500, 80, seed=42)
        G = build_interference_graph(positions, 80)
        chrom = random_chromosome(10, 504, 8)
        
        metrics = compute_metrics(chrom, positions, G, 504, 8)
        
        assert 'total_cost' in metrics
        assert 'pci_collisions' in metrics
        assert 'per_cell' in metrics
        assert 'tac_counts' in metrics
        assert len(metrics['per_cell']) == 10
    
    def test_per_cell_fields(self):
        positions = generate_cells(5, 300, 60, seed=42)
        G = build_interference_graph(positions, 60)
        chrom = random_chromosome(5, 504, 8)
        
        metrics = compute_metrics(chrom, positions, G, 504, 8)
        
        cell = metrics['per_cell'][0]
        assert 'cell_id' in cell
        assert 'PCI' in cell
        assert 'TAC' in cell
        assert 'degree' in cell


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

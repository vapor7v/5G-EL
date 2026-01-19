"""
Configuration module for AI PCI TAC Planner.
Provides type-safe, validated configuration using dataclasses.
"""

from dataclasses import dataclass, field
from typing import Optional
import logging


@dataclass
class NetworkConfig:
    """Configuration for network simulation parameters."""
    n_cells: int = 36
    area_size: int = 1000  # meters
    cell_radius: int = 120  # meters
    pci_max: int = 504  # LTE/5G NR PCI range: 0-503
    tac_max: int = 8  # Number of distinct TACs

    def __post_init__(self):
        if self.n_cells < 1:
            raise ValueError("n_cells must be at least 1")
        if self.cell_radius <= 0:
            raise ValueError("cell_radius must be positive")
        if self.pci_max < 1 or self.pci_max > 504:
            raise ValueError("pci_max must be between 1 and 504")
        if self.tac_max < 1:
            raise ValueError("tac_max must be at least 1")


@dataclass
class GAConfig:
    """Configuration for Genetic Algorithm parameters."""
    pop_size: int = 100
    generations: int = 300
    tournament_k: int = 3
    crossover_rate: float = 0.8
    mutation_rate: float = 0.15
    elitism_rate: float = 0.05  # Top 5% preserved
    adaptive_mutation: bool = True
    seed: Optional[int] = 42

    def __post_init__(self):
        if self.pop_size < 10:
            raise ValueError("pop_size must be at least 10")
        if not (0 <= self.crossover_rate <= 1):
            raise ValueError("crossover_rate must be between 0 and 1")
        if not (0 <= self.mutation_rate <= 1):
            raise ValueError("mutation_rate must be between 0 and 1")
        if not (0 <= self.elitism_rate <= 0.5):
            raise ValueError("elitism_rate must be between 0 and 0.5")


@dataclass
class CostWeights:
    """Weights for the cost function components."""
    alpha: float = 10.0  # PCI collision penalty
    beta: float = 1.0    # TAC overlap penalty  
    gamma: float = 0.5   # TAC load-imbalance penalty
    delta: float = 2.0   # PSS (mod-3) collision penalty (5G NR specific)

    def __post_init__(self):
        if any(w < 0 for w in [self.alpha, self.beta, self.gamma, self.delta]):
            raise ValueError("All weights must be non-negative")


@dataclass
class PlannerConfig:
    """Master configuration combining all sub-configs."""
    network: NetworkConfig = field(default_factory=NetworkConfig)
    ga: GAConfig = field(default_factory=GAConfig)
    weights: CostWeights = field(default_factory=CostWeights)
    output_dir: str = "sample_results"
    log_level: str = "INFO"

    def get_logger(self, name: str = "pci_tac_planner") -> logging.Logger:
        """Create and return a configured logger."""
        logger = logging.getLogger(name)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s | %(levelname)s | %(message)s',
                datefmt='%H:%M:%S'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.setLevel(getattr(logging, self.log_level.upper()))
        return logger


# Preset configurations for common scenarios
PRESETS = {
    "Small Network": PlannerConfig(
        network=NetworkConfig(n_cells=36, area_size=1000, cell_radius=120),
        ga=GAConfig(pop_size=60, generations=150, seed=42)
    ),
    "Large Network": PlannerConfig(
        network=NetworkConfig(n_cells=144, area_size=4000, cell_radius=200),
        ga=GAConfig(pop_size=150, generations=500, seed=42)
    ),
}


def get_preset(name: str) -> PlannerConfig:
    """Get a preset configuration by name."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {list(PRESETS.keys())}")
    return PRESETS[name]

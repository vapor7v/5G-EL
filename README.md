# 📡 AI-based PCI & TAC Planner for 5G Networks

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-red.svg)

**Optimize Physical Cell Identity (PCI) and Tracking Area Code (TAC) assignments using AI-powered Genetic Algorithms**

[Features](#-features) • [Quick Start](#-quick-start) • [Usage](#-usage) • [Documentation](#-documentation)

</div>

---

## 🎯 What is this?

In 5G/LTE networks, each cell needs unique identifiers (PCI) to avoid interference with neighbors, and logical groupings (TAC) for efficient mobility management. Manual assignment becomes impractical as networks grow.

This tool uses a **Genetic Algorithm (GA)** to automatically find optimal PCI and TAC assignments that:
- ✅ Minimize PCI collisions between neighboring cells
- ✅ Avoid PSS (mod-3) collisions for 5G NR compliance
- ✅ Balance TAC distribution across the network
- ✅ Create geographically coherent TAC zones

## ✨ Features

### 🧬 Algorithm Enhancements
- **Elitism**: Preserves top 5% of solutions across generations
- **Adaptive Mutation**: Reduces mutation rate as population converges
- **Separate PCI/TAC Crossover**: Better recombination for each component
- **Local Search Refinement**: Optional hill-climbing post-processing
- **PSS (mod-3) Constraint**: 5G NR-specific collision avoidance

### 📊 Baseline Methods
- **Greedy Coloring**: Fast heuristic by node degree
- **DSatur Algorithm**: Smarter coloring using saturation degree
- **Geographic TAC Clustering**: K-means based spatial grouping
- **Supervised ML**: RandomForest predictor trained on optimal assignments

### 🎨 Interactive Web UI
- Modern dark theme with gradient accents
- Interactive Plotly network visualizations
- Real-time GA progress with convergence charts
- Side-by-side method comparison
- One-click CSV/report export

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to the project
cd ai_pci_tac_planner

# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Run the Web UI

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501 in your browser.

### Run CLI

```bash
# Quick demo
python ai_pci_tac_planner.py --preset demo

# Custom parameters
python ai_pci_tac_planner.py --n_cells 50 --generations 200 --local-search

# Large network with all features
python ai_pci_tac_planner.py --preset large --local-search --log-level DEBUG
```

## 📖 Usage

### Presets

| Preset | Cells | Area | Generations | Use Case |
|--------|-------|------|-------------|----------|
| `demo` | 20 | 500m | 100 | Quick testing |
| `small` | 36 | 1000m | 150 | Small deployments |
| `medium` | 64 | 2000m | 300 | Typical urban |
| `large` | 144 | 4000m | 500 | Dense urban |
| `stress` | 200 | 5000m | 800 | Performance testing |

### CLI Arguments

```
Network Parameters:
  --n_cells INT       Number of cells (default: 36)
  --area_size INT     Square area side in meters (default: 1000)
  --cell_radius INT   Cell coverage radius in meters (default: 120)
  --pci_max INT       PCI range 0 to pci_max-1 (default: 504)
  --tac_max INT       Number of TAC values (default: 8)

GA Parameters:
  --pop_size INT      Population size (default: 100)
  --generations INT   Number of generations (default: 300)
  --seed INT          Random seed for reproducibility
  --no-adaptive       Disable adaptive mutation
  --local-search      Apply local search after GA

Output:
  --output-dir STR    Output directory (default: sample_results)
  --log-level STR     Logging level: DEBUG, INFO, WARNING, ERROR
```

### Python API

```python
from config import PlannerConfig, NetworkConfig, GAConfig
from utils import generate_cells, build_interference_graph, compute_cost
from ai_pci_tac_planner import run_ga

# Create config
config = PlannerConfig(
    network=NetworkConfig(n_cells=50, area_size=1500),
    ga=GAConfig(generations=200, adaptive_mutation=True)
)

# Generate network
positions = generate_cells(50, 1500, 120, seed=42)
G = build_interference_graph(positions, 120)

# Run optimization
best, scores, history = run_ga(positions, G, config)

# Get results
result = compute_cost(best, positions, G, 504, 8)
print(f"PCI Collisions: {result.pci_collisions}")
```

## 📁 Project Structure

```
ai_pci_tac_planner/
├── ai_pci_tac_planner.py   # Main CLI application
├── streamlit_app.py        # Interactive web UI
├── config.py               # Configuration dataclasses
├── utils.py                # Core utility functions
├── baselines.py            # Baseline algorithms
├── requirements.txt        # Dependencies
├── README.md               # This file
├── report_template.md      # Academic report template
└── sample_results/         # Output files
    ├── best_assignment.csv
    ├── pci_assignment.png
    ├── tac_assignment.png
    ├── ga_progress.png
    └── summary.txt
```

## 📊 Cost Function

The optimization minimizes:

```
Cost = α × PCI_collisions + δ × PSS_collisions + β × TAC_overlaps + γ × TAC_variance
```

Where:
- **PCI collisions**: Adjacent cells with identical PCI
- **PSS collisions**: Adjacent cells with PCI mod 3 equal (5G NR)
- **TAC overlaps**: Adjacent cells in same TAC
- **TAC variance**: Imbalance in cells per TAC

Default weights: α=10, δ=2, β=1, γ=0.5

## 🧪 Testing

```bash
# Run tests (requires pytest)
pip install pytest
python -m pytest tests/ -v
```

## 📈 Performance Tips

1. **Start with presets**: Use `--preset demo` for quick iteration
2. **Enable local search**: `--local-search` often eliminates remaining collisions
3. **Increase generations for large networks**: 500+ for >100 cells
4. **Use adaptive mutation**: Enabled by default, helps convergence
5. **Set seed for reproducibility**: `--seed 42`

## 🔬 Technical Details

### Genetic Algorithm
- **Chromosome**: `[PCI_0..PCI_n-1, TAC_0..TAC_n-1]`
- **Selection**: Tournament (k=3)
- **Crossover**: Two-point, separate for PCI/TAC
- **Mutation**: Adaptive rate, small perturbation + random reset
- **Elitism**: Top 5% preserved

### Interference Graph
Cells are connected if coverage areas overlap:
```
distance(cell_i, cell_j) <= 2 × radius × 0.98
```

## 📄 License

MIT License - feel free to use and modify.

## 🙏 Acknowledgments

- Inspired by real-world 5G network planning challenges
- Built with [Streamlit](https://streamlit.io/), [NetworkX](https://networkx.org/), and [Plotly](https://plotly.com/)

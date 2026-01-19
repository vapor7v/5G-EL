"""
AI PCI & TAC Planner - Enhanced Streamlit Application

Features:
- Modern dark theme with gradient accents
- Interactive Plotly visualizations
- Real-time progress tracking
- Method comparison dashboard
- Preset configurations
- Export functionality
"""

import streamlit as st
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import random
import os
from io import BytesIO
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import local modules
import baselines
from config import PlannerConfig, NetworkConfig, GAConfig, CostWeights, PRESETS
from utils import (
    generate_cells, build_interference_graph, compute_cost, compute_metrics,
    random_chromosome, local_search_refinement, CostResult
)

# Page configuration
st.set_page_config(
    page_title='AI PCI & TAC Planner',
    page_icon='📡',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Custom CSS for modern dark theme
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary: #00D4AA;
        --secondary: #7C3AED;
        --accent: #F59E0B;
        --bg-dark: #0F172A;
        --bg-card: #1E293B;
        --text-primary: #F1F5F9;
        --text-secondary: #94A3B8;
    }
    
    /* Global styles */
    .stApp {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    }
    
    /* Headers */
    h1, h2, h3 {
        background: linear-gradient(90deg, #00D4AA, #7C3AED);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1E293B 0%, #334155 100%);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #00D4AA;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #00D4AA 0%, #059669 100%);
        color: #0F172A;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        box-shadow: 0 0 20px rgba(0, 212, 170, 0.4);
        transform: translateY(-2px);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%);
    }
    
    /* Input styling */
    .stNumberInput > div > div > input {
        background-color: #1E293B;
        border: 1px solid #334155;
        color: #F1F5F9;
        border-radius: 6px;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #1E293B;
        border-radius: 8px;
    }
    
    /* Success message */
    .success-box {
        background: linear-gradient(135deg, rgba(0, 212, 170, 0.1), rgba(5, 150, 105, 0.1));
        border: 1px solid #00D4AA;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    
    /* Info tooltip */
    .tooltip {
        position: relative;
        display: inline-block;
        cursor: help;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #1E293B;
    }
    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
    }
</style>
""", unsafe_allow_html=True)


def create_plotly_network(positions, G, pci, tac, pci_max, tac_max):
    """Create an interactive Plotly network visualization."""
    
    # Count collisions first
    collision_count = 0
    collision_edges = []
    normal_edges = []
    
    for u, v in G.edges():
        if pci[u] == pci[v]:
            collision_count += 1
            collision_edges.append((u, v))
        else:
            normal_edges.append((u, v))
    
    # Create normal edges
    edge_x = []
    edge_y = []
    for u, v in normal_edges:
        x0, y0 = positions[u]
        x1, y1 = positions[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode='lines',
        line=dict(width=1, color='#334155'),
        hoverinfo='none',
        opacity=0.5,
        name='Interference Links'
    )
    
    # Create collision edges (will be drawn on top)
    collision_x = []
    collision_y = []
    for u, v in collision_edges:
        x0, y0 = positions[u]
        x1, y1 = positions[v]
        collision_x.extend([x0, x1, None])
        collision_y.extend([y0, y1, None])
    
    # Node trace
    node_x = positions[:, 0]
    node_y = positions[:, 1]
    
    # Hover text
    hover_text = [
        f"<b>Cell {i}</b><br>"
        f"PCI: {pci[i]}<br>"
        f"TAC: {tac[i]}<br>"
        f"Neighbors: {G.degree(i)}<br>"
        f"Position: ({positions[i, 0]:.0f}, {positions[i, 1]:.0f})"
        for i in range(len(positions))
    ]
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        text=[str(i) for i in range(len(positions))],
        textposition='middle center',
        textfont=dict(size=10, color='white'),
        hovertext=hover_text,
        hoverinfo='text',
        marker=dict(
            size=30,
            color=pci,
            colorscale='Viridis',
            colorbar=dict(
                title='PCI',
                thickness=15,
                x=1.02
            ),
            line=dict(width=2, color='white')
        ),
        name='Cells'
    )
    
    # Collision edge trace (drawn last so it's on top)
    collision_edge_trace = go.Scatter(
        x=collision_x, y=collision_y,
        mode='lines',
        line=dict(width=5, color='#EF4444'),
        hoverinfo='text',
        hovertext=f'PCI Collision ({collision_count} total)',
        name=f'PCI Collisions ({collision_count})',
        visible=True if collision_count > 0 else 'legendonly'
    )
    
    # Create figure - collision edges drawn LAST (on top of everything)
    fig = go.Figure(data=[edge_trace, node_trace, collision_edge_trace])
    
    # Title reflects collision status
    if collision_count > 0:
        title = f'⚠️ Network View - {collision_count} PCI Collision(s) Detected!'
    else:
        title = '✅ Network View - No PCI Collisions'
    
    fig.update_layout(
        title=title,
        showlegend=True,
        hovermode='closest',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='rgba(15, 23, 42, 0.9)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'),
        height=500,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def create_tac_map(positions, tac, tac_max, area_size):
    """Create TAC zone visualization with Plotly."""
    
    fig = go.Figure()
    
    # Color palette for TACs
    colors = px.colors.qualitative.Set3[:tac_max]
    
    for t in range(tac_max):
        mask = tac == t
        if np.any(mask):
            fig.add_trace(go.Scatter(
                x=positions[mask, 0],
                y=positions[mask, 1],
                mode='markers+text',
                text=[str(i) for i in np.where(mask)[0]],
                textposition='middle center',
                textfont=dict(size=9, color='#0F172A'),
                name=f'TAC {t}',
                marker=dict(
                    size=35,
                    color=colors[t % len(colors)],
                    line=dict(width=2, color='white')
                ),
                hovertemplate=f'TAC {t}<br>Cell %{{text}}<extra></extra>'
            ))
    
    fig.update_layout(
        title='TAC Zone Distribution',
        xaxis=dict(range=[0, area_size], title='X (meters)'),
        yaxis=dict(range=[0, area_size], title='Y (meters)'),
        plot_bgcolor='rgba(15, 23, 42, 0.9)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'),
        height=450,
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    
    return fig


def create_convergence_chart(best_scores, method_name='GA'):
    """Create animated convergence chart."""
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(range(len(best_scores))),
        y=best_scores,
        mode='lines',
        fill='tozeroy',
        fillcolor='rgba(0, 212, 170, 0.2)',
        line=dict(color='#00D4AA', width=3),
        name='Best Cost'
    ))
    
    fig.update_layout(
        title=f'{method_name} Convergence',
        xaxis_title='Generation',
        yaxis_title='Best Cost',
        plot_bgcolor='rgba(15, 23, 42, 0.9)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'),
        height=300
    )
    
    return fig


def create_comparison_chart(metrics_dict):
    """Create method comparison bar chart."""
    
    methods = list(metrics_dict.keys())
    
    fig = make_subplots(
        rows=1, cols=4,
        subplot_titles=['Total Cost', 'PCI Collisions', 'TAC Overlaps', 'TAC Variance']
    )
    
    colors = {'Greedy': '#F59E0B', 'DSatur': '#8B5CF6', 'Supervised': '#EC4899', 'GA': '#00D4AA'}
    
    for i, method in enumerate(methods):
        m = metrics_dict[method]
        color = colors.get(method, '#6366F1')
        
        fig.add_trace(go.Bar(
            x=[method], y=[m['cost']],
            name=method if i == 0 else None,
            marker_color=color,
            showlegend=False
        ), row=1, col=1)
        
        fig.add_trace(go.Bar(
            x=[method], y=[m['pci_collisions']],
            marker_color=color,
            showlegend=False
        ), row=1, col=2)
        
        fig.add_trace(go.Bar(
            x=[method], y=[m['tac_overlaps']],
            marker_color=color,
            showlegend=False
        ), row=1, col=3)
        
        fig.add_trace(go.Bar(
            x=[method], y=[m['tac_variance']],
            marker_color=color,
            showlegend=False
        ), row=1, col=4)
    
    fig.update_layout(
        title='Method Comparison',
        plot_bgcolor='rgba(15, 23, 42, 0.9)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'),
        height=350,
        showlegend=False
    )
    
    return fig


def run_ga_with_progress(positions, G, config, progress_bar, log_container):
    """Run GA with visual progress updates."""
    
    ga = config.ga
    net = config.network
    weights = config.weights
    
    if ga.seed is not None:
        random.seed(ga.seed)
        np.random.seed(ga.seed)
    
    n = len(positions)
    elite_count = max(1, int(ga.pop_size * ga.elitism_rate))
    
    pop = [random_chromosome(n, net.pci_max, net.tac_max) for _ in range(ga.pop_size)]
    
    best_scores = []
    best_individual = None
    best_score = float('inf')
    
    log_lines = []
    
    for gen in range(ga.generations):
        scores = [compute_cost(ind, positions, G, net.pci_max, net.tac_max, weights).total_cost for ind in pop]
        sorted_indices = np.argsort(scores)
        
        if scores[sorted_indices[0]] < best_score:
            best_score = scores[sorted_indices[0]]
            best_individual = pop[sorted_indices[0]].copy()
            
            result = compute_cost(best_individual, positions, G, net.pci_max, net.tac_max, weights)
            log_lines.append(f"Gen {gen}: cost={result.total_cost:.2f} | PCI_coll={result.pci_collisions}")
        
        best_scores.append(best_score)
        
        # Update progress
        progress = (gen + 1) / ga.generations
        progress_bar.progress(progress, text=f"Generation {gen+1}/{ga.generations} | Best: {best_score:.2f}")
        
        # Calculate convergence factor
        score_std = np.std(scores)
        convergence_factor = 1.0 / (1.0 + score_std / 10.0) if score_std > 0 else 1.0
        
        # Build next generation
        new_pop = [pop[i].copy() for i in sorted_indices[:elite_count]]
        
        while len(new_pop) < ga.pop_size:
            # Tournament selection
            selected_idx = random.sample(range(len(pop)), ga.tournament_k)
            best_idx = min(selected_idx, key=lambda i: scores[i])
            parent1 = pop[best_idx].copy()
            
            selected_idx = random.sample(range(len(pop)), ga.tournament_k)
            best_idx = min(selected_idx, key=lambda i: scores[i])
            parent2 = pop[best_idx].copy()
            
            if random.random() < ga.crossover_rate:
                # Two-point crossover
                child1, child2 = parent1.copy(), parent2.copy()
                if n >= 4:
                    p1, p2 = sorted(random.sample(range(1, n-1), 2))
                    child1[p1:p2] = parent2[p1:p2]
                    child2[p1:p2] = parent1[p1:p2]
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
            # Mutation
            effective_rate = max(0.02, ga.mutation_rate * (1 - 0.7 * convergence_factor)) if ga.adaptive_mutation else ga.mutation_rate
            
            for child in [child1, child2]:
                for i in range(n):
                    if random.random() < effective_rate:
                        child[i] = np.random.randint(0, net.pci_max)
                    if random.random() < effective_rate:
                        child[n+i] = np.random.randint(0, net.tac_max)
                
                if len(new_pop) < ga.pop_size:
                    new_pop.append(child)
        
        pop = new_pop
    
    # Update log
    if log_container is not None:
        with log_container:
            st.code('\n'.join(log_lines[-10:]), language='text')
    
    return best_individual, best_scores


# Initialize session state
if 'metrics' not in st.session_state:
    st.session_state['metrics'] = {}
if 'best_chromosome' not in st.session_state:
    st.session_state['best_chromosome'] = None
if 'config_hash' not in st.session_state:
    st.session_state['config_hash'] = None

# Header
st.markdown("""
<div style="text-align: center; padding: 20px 0;">
    <h1 style="font-size: 2.5rem; margin-bottom: 10px;">📡 AI PCI & TAC Planner</h1>
    <p style="color: #94A3B8; font-size: 1.1rem;">
        Genetic Algorithm-based optimization for 5G network planning
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    # Preset selection
    preset_name = st.selectbox(
        'Preset Configuration',
        ['Custom'] + list(PRESETS.keys()),
        help='Select a preset or customize parameters below'
    )
    
    if preset_name != 'Custom':
        preset = PRESETS[preset_name]
        default_net = preset.network
        default_ga = preset.ga
    else:
        default_net = NetworkConfig()
        default_ga = GAConfig()
    
    st.markdown("---")
    st.markdown("#### 📶 Network Parameters")
    
    n_cells = st.slider('Number of Cells', 10, 200, default_net.n_cells,
                        help='Total cells to simulate in the network')
    area_size = st.slider('Area Size (m)', 500, 5000, default_net.area_size,
                          help='Side length of the square coverage area')
    cell_radius = st.slider('Cell Radius (m)', 50, 500, default_net.cell_radius,
                            help='Coverage radius of each cell')
    pci_max = st.number_input('PCI Range', 2, 504, default_net.pci_max,
                              help='Physical Cell Identity range (0 to PCI_max-1)')
    tac_max = st.number_input('TAC Count', 2, 32, default_net.tac_max,
                              help='Number of distinct Tracking Area Codes')
    
    st.markdown("---")
    st.markdown("#### 🧬 GA Parameters")
    
    pop_size = st.slider('Population Size', 20, 300, default_ga.pop_size)
    generations = st.slider('Generations', 50, 1000, default_ga.generations)
    seed = st.number_input('Random Seed', value=default_ga.seed or 42)
    adaptive = st.checkbox('Adaptive Mutation', value=default_ga.adaptive_mutation,
                           help='Reduce mutation rate as population converges')
    local_search = st.checkbox('Local Search Refinement', value=False,
                               help='Apply hill-climbing after GA completes')
    
    st.markdown("---")
    st.markdown("#### 🎯 Actions")
    
    col1, col2 = st.columns(2)
    with col1:
        run_all = st.button('🚀 Run All', use_container_width=True)
    with col2:
        run_ga = st.button('🧬 GA Only', use_container_width=True)
    
    run_greedy = st.button('📊 Greedy Baseline', use_container_width=True)
    run_dsatur = st.button('🎨 DSatur Baseline', use_container_width=True)

# Build config
config = PlannerConfig(
    network=NetworkConfig(
        n_cells=int(n_cells),
        area_size=int(area_size),
        cell_radius=int(cell_radius),
        pci_max=int(pci_max),
        tac_max=int(tac_max)
    ),
    ga=GAConfig(
        pop_size=int(pop_size),
        generations=int(generations),
        seed=int(seed),
        adaptive_mutation=adaptive
    )
)

# Generate network
positions = generate_cells(config.network.n_cells, config.network.area_size, 
                          config.network.cell_radius, config.ga.seed)
G = build_interference_graph(positions, config.network.cell_radius)

# Clear metrics if network configuration changed (prevents index errors)
current_config_hash = (config.network.n_cells, config.network.area_size, 
                       config.network.cell_radius, config.ga.seed)
if st.session_state['config_hash'] != current_config_hash:
    st.session_state['metrics'] = {}
    st.session_state['best_chromosome'] = None
    st.session_state['config_hash'] = current_config_hash

# Main content
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">{}</div>
        <div class="metric-label">Total Cells</div>
    </div>
    """.format(len(positions)), unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">{}</div>
        <div class="metric-label">Interference Links</div>
    </div>
    """.format(len(G.edges())), unsafe_allow_html=True)

with col3:
    avg_deg = np.mean([G.degree(n) for n in G.nodes()])
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">{:.1f}</div>
        <div class="metric-label">Avg Degree</div>
    </div>
    """.format(avg_deg), unsafe_allow_html=True)

st.markdown("---")

# Run algorithms
if run_greedy or run_all:
    with st.spinner('Running Greedy baseline...'):
        pci_greedy = baselines.greedy_color_pci(positions, G, pci_max=config.network.pci_max)
        tac_greedy = baselines.balanced_tac_assignment(positions, G, tac_max=config.network.tac_max)
        chrom_greedy = np.concatenate([pci_greedy, tac_greedy])
        result = compute_cost(chrom_greedy, positions, G, config.network.pci_max, 
                             config.network.tac_max, config.weights)
        
        st.session_state['metrics']['Greedy'] = {
            'cost': result.total_cost,
            'pci_collisions': result.pci_collisions,
            'tac_overlaps': result.tac_overlaps,
            'tac_variance': result.tac_variance,
            'pci': pci_greedy,
            'tac': tac_greedy
        }
    st.success('✅ Greedy baseline complete!')

if run_dsatur or run_all:
    with st.spinner('Running DSatur baseline...'):
        pci_dsatur = baselines.dsatur_color_pci(positions, G, pci_max=config.network.pci_max)
        tac_dsatur = baselines.geographic_tac_clustering(positions, config.network.tac_max, 
                                                         random_state=config.ga.seed)
        chrom_dsatur = np.concatenate([pci_dsatur, tac_dsatur])
        result = compute_cost(chrom_dsatur, positions, G, config.network.pci_max,
                             config.network.tac_max, config.weights)
        
        st.session_state['metrics']['DSatur'] = {
            'cost': result.total_cost,
            'pci_collisions': result.pci_collisions,
            'tac_overlaps': result.tac_overlaps,
            'tac_variance': result.tac_variance,
            'pci': pci_dsatur,
            'tac': tac_dsatur
        }
    st.success('✅ DSatur baseline complete!')

if run_ga or run_all:
    st.markdown("### 🧬 Running Genetic Algorithm")
    progress_bar = st.progress(0, text="Initializing...")
    log_container = st.empty()
    
    best_ind, best_scores = run_ga_with_progress(positions, G, config, progress_bar, log_container)
    
    if local_search and best_ind is not None:
        st.info("Applying local search refinement...")
        best_ind, _ = local_search_refinement(
            best_ind, positions, G,
            config.network.pci_max, config.network.tac_max,
            config.weights
        )
    
    if best_ind is not None:
        n = len(positions)
        best_pci = best_ind[:n].astype(int)
        best_tac = best_ind[n:].astype(int)
        
        result = compute_cost(best_ind, positions, G, config.network.pci_max,
                             config.network.tac_max, config.weights)
        
        st.session_state['metrics']['GA'] = {
            'cost': result.total_cost,
            'pci_collisions': result.pci_collisions,
            'tac_overlaps': result.tac_overlaps,
            'tac_variance': result.tac_variance,
            'pci': best_pci,
            'tac': best_tac,
            'scores': best_scores
        }
        st.session_state['best_chromosome'] = best_ind
        
        st.success(f'✅ GA complete! Final cost: {result.total_cost:.2f}')

# Display results
if st.session_state['metrics']:
    st.markdown("---")
    st.markdown("## 📊 Results Dashboard")
    
    # Comparison table
    metrics_df = pd.DataFrame([
        {
            'Method': method,
            'Total Cost': f"{m['cost']:.2f}",
            'PCI Collisions': m['pci_collisions'],
            'TAC Overlaps': m['tac_overlaps'],
            'TAC Variance': f"{m['tac_variance']:.2f}"
        }
        for method, m in st.session_state['metrics'].items()
    ])
    
    st.dataframe(metrics_df, hide_index=True, use_container_width=True)
    
    # Comparison chart
    if len(st.session_state['metrics']) > 1:
        st.plotly_chart(create_comparison_chart(st.session_state['metrics']), 
                       use_container_width=True)
    
    # Visualizations
    st.markdown("---")
    st.markdown("## 🗺️ Network Visualization")
    
    # Select method to visualize
    viz_method = st.selectbox('Visualize Method', list(st.session_state['metrics'].keys()))
    m = st.session_state['metrics'][viz_method]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(
            create_plotly_network(positions, G, m['pci'], m['tac'], 
                                 config.network.pci_max, config.network.tac_max),
            use_container_width=True
        )
    
    with col2:
        st.plotly_chart(
            create_tac_map(positions, m['tac'], config.network.tac_max, config.network.area_size),
            use_container_width=True
        )
    
    # Convergence chart for GA
    if 'GA' in st.session_state['metrics'] and 'scores' in st.session_state['metrics']['GA']:
        st.plotly_chart(
            create_convergence_chart(st.session_state['metrics']['GA']['scores']),
            use_container_width=True
        )
    
    # Export
    st.markdown("---")
    st.markdown("### 📥 Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if viz_method in st.session_state['metrics']:
            m = st.session_state['metrics'][viz_method]
            df = pd.DataFrame({
                'cell_id': np.arange(len(positions)),
                'x': positions[:, 0],
                'y': positions[:, 1],
                'PCI': m['pci'],
                'TAC': m['tac']
            })
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                f'📄 Download {viz_method} Assignment (CSV)',
                data=csv,
                file_name=f'{viz_method.lower()}_assignment.csv',
                mime='text/csv'
            )
    
    with col2:
        summary = "\n".join([
            f"{method}: cost={m['cost']:.2f}, PCI_coll={m['pci_collisions']}, TAC_ovl={m['tac_overlaps']}"
            for method, m in st.session_state['metrics'].items()
        ])
        st.download_button(
            '📊 Download Summary',
            data=summary.encode('utf-8'),
            file_name='comparison_summary.txt',
            mime='text/plain'
        )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; color: #64748B;">
    <p>AI PCI & TAC Planner v2.0 | Built with Streamlit & Plotly</p>
    <p>Optimizing 5G networks with Genetic Algorithms</p>
</div>
""", unsafe_allow_html=True)

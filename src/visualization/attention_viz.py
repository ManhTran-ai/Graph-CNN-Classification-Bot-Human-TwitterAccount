"""
Attention Visualization for GAT models.
Visualizes attention weights from trained Graph Attention Networks.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import torch

logger = logging.getLogger(__name__)


def extract_attention_weights(
    model,
    data,
    device: Optional[str] = None
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Extract attention weights from a trained GAT model.

    Args:
        model: HybridGAT model with return_attention=True in forward
        data: PyG Data object
        device: Device to run on

    Returns:
        Tuple of (edge_index, attention_weights) or None if extraction fails
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model = model.to(device)
    data = data.to(device)

    model(data, return_attention=True)

    attn = model.get_attention_weights()
    if attn is None:
        logger.warning("No attention weights captured. Did you pass return_attention=True?")
        return None

    edge_idx, attn_weights = attn
    logger.info(f"Extracted {attn_weights.shape[0]} attention weights")
    return edge_idx, attn_weights


def plot_attention_heatmap(
    model,
    data,
    n_samples: int = 100,
    save_path: str = "attention_heatmap.png"
) -> None:
    """
    Visualize attention weight distribution and top edges.

    Args:
        model: Trained GAT model
        data: PyG Data object
        n_samples: Number of sample nodes to visualize
        save_path: Path to save figure
    """
    result = extract_attention_weights(model, data)
    if result is None:
        return

    edge_idx, attn_weights = result
    attn_np = attn_weights.squeeze().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax1 = axes[0]
    ax1.hist(attn_np, bins=50, color="#2196F3", alpha=0.7, edgecolor="white")
    ax1.set_title("Attention Weight Distribution")
    ax1.set_xlabel("Attention Weight")
    ax1.set_ylabel("Frequency")
    ax1.axvline(attn_np.mean(), color="#F44336", linestyle="--", label=f"Mean={attn_np.mean():.4f}")
    ax1.legend()

    ax2 = axes[1]
    top_n = min(50, len(attn_np))
    top_indices = np.argsort(attn_np)[-top_n:]
    ax2.barh(range(top_n), attn_np[top_indices], color="#4CAF50", alpha=0.8)
    ax2.set_title(f"Top {top_n} Attention Weights")
    ax2.set_xlabel("Attention Weight")

    ax3 = axes[2]
    top_edges = edge_idx[:, top_indices].cpu().numpy()
    unique_sources = np.unique(top_edges[0])
    src_counts = [np.sum(top_edges[0] == s) for s in unique_sources]
    ax3.bar(range(len(unique_sources)), src_counts, color="#FF9800", alpha=0.8)
    ax3.set_title("Most-Attended Source Nodes")
    ax3.set_xlabel("Node Index")
    ax3.set_ylabel("Edge Count")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Attention heatmap saved to {save_path}")


def plot_attention_subgraph(
    model,
    data,
    n_display: int = 150,
    labels=None,
    save_path: str = "attention_subgraph.png"
) -> None:
    """
    Plot a subgraph showing edges with highest attention weights.

    Args:
        model: Trained GAT model
        data: PyG Data object
        n_display: Number of top edges to show
        labels: Optional label array [N]
        save_path: Path to save figure
    """
    result = extract_attention_weights(model, data)
    if result is None:
        return

    edge_idx, attn_weights = result
    attn_np = attn_weights.squeeze().cpu().numpy()
    edge_np = edge_idx.cpu().numpy()

    top_k = min(n_display, len(attn_np))
    top_indices = np.argsort(attn_np)[-top_k:]

    G = nx.DiGraph()
    edge_colors = []

    for e in top_indices:
        src = int(edge_np[0, e])
        dst = int(edge_np[1, e])
        w = float(attn_np[e])
        G.add_edge(src, dst, weight=w)
        edge_colors.append(w)

    n_nodes = len(G.nodes())
    logger.info(f"Drawing attention subgraph: {n_nodes} nodes, {len(G.edges())} edges")

    if labels is not None:
        labels_np = labels.cpu().numpy() if hasattr(labels, "cpu") else labels
        node_colors = [
            "#F44336" if labels_np[n] == 1 else "#2196F3"
            for n in G.nodes()
        ]
    else:
        node_colors = "#9C27B0"

    fig, ax = plt.subplots(figsize=(14, 12))

    max_edges = min(300, len(G.edges()))
    if max_edges < len(G.edges()):
        subgraph_edges = list(G.edges())[:max_edges]
        subgraph = G.edge_subgraph(subgraph_edges).copy()
    else:
        subgraph = G

    try:
        pos = nx.spring_layout(subgraph, seed=42, k=0.5)
    except Exception:
        pos = nx.kamada_kawai_layout(subgraph)

    edge_weights_normalized = [
        subgraph[u][v]["weight"] * 4 for u, v in subgraph.edges()
    ]

    nx.draw(
        subgraph, pos, ax=ax,
        node_color=node_colors[:len(subgraph.nodes())],
        node_size=50,
        alpha=0.85,
        arrows=True,
        with_labels=False,
        edge_color=edge_weights_normalized[:len(subgraph.edges())],
        edge_cmap=plt.cm.YlOrRd,
        width=1.5
    )

    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2196F3", markersize=10, label="Human"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#F44336", markersize=10, label="Bot"),
    ]
    if labels is not None:
        ax.legend(handles=legend_elements, loc="upper right")

    ax.set_title(f"High-Attention Edges Subgraph ({len(subgraph.nodes())} nodes, {len(subgraph.edges())} edges)")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Attention subgraph saved to {save_path}")


def plot_attention_vs_degree(
    model,
    data,
    labels=None,
    save_path: str = "attention_vs_degree.png"
) -> None:
    """
    Analyze the relationship between attention weight and node degree.

    Args:
        model: Trained GAT model
        data: PyG Data object
        labels: Optional label array [N]
        save_path: Path to save figure
    """
    result = extract_attention_weights(model, data)
    if result is None:
        return

    edge_idx, attn_weights = result
    attn_np = attn_weights.squeeze().cpu().numpy()
    edge_np = edge_idx.cpu().numpy()

    src_nodes = edge_np[0]
    unique, counts = np.unique(src_nodes, return_counts=True)
    degree_map = dict(zip(unique, counts))

    avg_attn_per_node = {}
    for i, e in enumerate(src_nodes):
        node = int(e)
        if node not in avg_attn_per_node:
            avg_attn_per_node[node] = []
        avg_attn_per_node[node].append(float(attn_np[i]))

    for node in avg_attn_per_node:
        avg_attn_per_node[node] = np.mean(avg_attn_per_node[node])

    nodes = list(avg_attn_per_node.keys())
    degrees = [degree_map.get(n, 0) for n in nodes]
    avg_attns = [avg_attn_per_node[n] for n in nodes]

    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(degrees, avg_attns, alpha=0.5, s=20, c="#2196F3")

    if labels is not None:
        labels_np = labels.cpu().numpy() if hasattr(labels, "cpu") else labels
        bot_nodes = [n for n in nodes if n < len(labels_np) and labels_np[n] == 1]
        human_nodes = [n for n in nodes if n < len(labels_np) and labels_np[n] == 0]

        bot_deg = [degree_map.get(n, 0) for n in bot_nodes]
        bot_attn = [avg_attn_per_node[n] for n in bot_nodes]
        human_deg = [degree_map.get(n, 0) for n in human_nodes]
        human_attn = [avg_attn_per_node[n] for n in human_nodes]

        ax.scatter(bot_deg, bot_attn, alpha=0.6, s=30, c="#F44336", label="Bot")
        ax.scatter(human_deg, human_attn, alpha=0.6, s=30, c="#2196F3", label="Human")

    ax.set_xlabel("Node Degree (Incoming Edges)")
    ax.set_ylabel("Average Attention Received")
    ax.set_title("Node Degree vs Average Attention")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Attention vs degree plot saved to {save_path}")


if __name__ == "__main__":
    logger.info("Attention visualization module loaded.")

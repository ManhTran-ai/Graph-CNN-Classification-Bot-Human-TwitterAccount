"""
Graph Visualization utilities for Graph CNN Bot Detection.
Handles NetworkX graph plotting, EDA charts, and training curves.
"""

import logging
from pathlib import Path
from typing import Optional, List, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.manifold import TSNE

logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150


def plot_eda_dashboard(
    users_df,
    edges_df=None,
    label_col: str = "label",
    save_path: str = "eda_visualization.png"
) -> None:
    """
    Generate a 6-panel EDA dashboard.

    Args:
        users_df: User DataFrame
        edges_df: Optional edges DataFrame
        label_col: Name of the label column
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Twitter Bot Detection — Exploratory Data Analysis", fontsize=16, fontweight="bold")

    label_counts = users_df[label_col].value_counts()
    ax1 = axes[0, 0]
    labels_sorted = label_counts.sort_index()
    ax1.bar(
        ["Human (0)", "Bot (1)"],
        [labels_sorted.iloc[0] if len(labels_sorted) > 0 else 0,
         labels_sorted.iloc[1] if len(labels_sorted) > 1 else labels_sorted.iloc[0]],
        color=["#2196F3", "#F44336"]
    )
    ax1.set_title("Label Distribution")
    ax1.set_ylabel("Count")
    for i, v in enumerate(label_counts.values):
        ax1.text(i, v + 50, str(v), ha="center", fontweight="bold")

    ax2 = axes[0, 1]
    if "followers_count" in users_df.columns:
        bots = users_df[users_df[label_col] == 1]["followers_count"].clip(0, 10000)
        humans = users_df[users_df[label_col] == 0]["followers_count"].clip(0, 10000)
        ax2.hist([bots, humans], bins=50, label=["Bot", "Human"], alpha=0.7, color=["#F44336", "#2196F3"])
        ax2.set_title("Followers Count Distribution")
        ax2.legend()

    ax3 = axes[0, 2]
    if "statuses_count" in users_df.columns:
        bot_freq = users_df[users_df[label_col] == 1]["statuses_count"].clip(0, 50000)
        human_freq = users_df[users_df[label_col] == 0]["statuses_count"].clip(0, 50000)
        ax3.hist([bot_freq, human_freq], bins=50, label=["Bot", "Human"], alpha=0.7, color=["#F44336", "#2196F3"])
        ax3.set_title("Tweet Frequency")
        ax3.legend()

    ax4 = axes[1, 0]
    if edges_df is not None and len(edges_df) > 0:
        sample_size = min(200, len(users_df))
        sample_nodes = list(users_df.index[:sample_size])
        src_col = edges_df.columns[0] if len(edges_df.columns) > 0 else None
        dst_col = edges_df.columns[1] if len(edges_df.columns) > 1 else None
        if src_col and dst_col:
            sample_edges = edges_df[
                edges_df[src_col].isin(sample_nodes) &
                edges_df[dst_col].isin(sample_nodes)
            ].values.tolist()[:200]
            G = nx.DiGraph()
            G.add_nodes_from(sample_nodes)
            G.add_edges_from(sample_edges)
            node_colors = [
                "#F44336" if users_df.loc[n, label_col] == 1 else "#2196F3"
                for n in G.nodes() if n in users_df.index
            ]
            try:
                pos = nx.spring_layout(G, seed=42, k=0.5)
                nx.draw(
                    G, pos, ax=ax4, node_color=node_colors, node_size=20,
                    alpha=0.7, with_labels=False, arrows=False
                )
                ax4.set_title("Sample Graph (Red=Bot, Blue=Human)")
            except Exception:
                ax4.text(0.5, 0.5, "Graph too sparse to visualize", ha="center", va="center")
                ax4.set_title("Sample Graph")

    ax5 = axes[1, 1]
    numeric_cols = [c for c in ["followers_count", "friends_count", "statuses_count", label_col]
                   if c in users_df.columns]
    if len(numeric_cols) > 1:
        corr = users_df[numeric_cols].corr()
        sns.heatmap(corr, ax=ax5, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
        ax5.set_title("Feature Correlation with Label")
    else:
        ax5.axis("off")

    ax6 = axes[1, 2]
    ff_ratio_cols = ["followers_count", "friends_count"]
    if all(c in users_df.columns for c in ff_ratio_cols):
        bots_ff = (
            users_df[users_df[label_col] == 1]["followers_count"] /
            (users_df[users_df[label_col] == 1]["friends_count"] + 1)
        ).clip(0, 100).dropna()
        humans_ff = (
            users_df[users_df[label_col] == 0]["followers_count"] /
            (users_df[users_df[label_col] == 0]["friends_count"] + 1)
        ).clip(0, 100).dropna()
        if len(bots_ff) > 0 and len(humans_ff) > 0:
            ax6.hist([bots_ff, humans_ff], bins=50, label=["Bot", "Human"],
                     alpha=0.7, color=["#F44336", "#2196F3"])
            ax6.set_title("Follower/Following Ratio")
            ax6.legend()

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"EDA dashboard saved to {save_path}")


def plot_training_curves(
    history: dict,
    save_path: str = "training_curves.png"
) -> None:
    """Plot training loss and validation F1/accuracy curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["train_loss"], color="#2196F3", alpha=0.8)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(history["val_f1"], color="#F44336", alpha=0.8)
    axes[1].set_title("Validation F1 (Macro)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score")

    axes[2].plot(history["val_acc"], color="#4CAF50", alpha=0.8)
    axes[2].set_title("Validation Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Training curves saved to {save_path}")


def plot_confusion_matrices(
    results: list,
    save_path: str = "confusion_matrices.png"
) -> None:
    """Plot confusion matrices for all models."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, r in zip(axes, results):
        cm = r["confusion_matrix"]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Human", "Bot"],
            yticklabels=["Human", "Bot"]
        )
        ax.set_title(f"{r['model']}\nF1={r['f1_macro']:.3f}, AUC={r['auc_roc']:.3f}")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrices saved to {save_path}")


def plot_ablation_comparison(
    results: list,
    save_path: str = "ablation_comparison.png"
) -> None:
    """Plot bar chart comparing ablation study results."""
    models = [r["model"] for r in results]
    f1_scores = [r["f1_macro"] for r in results]
    auc_scores = [r["auc_roc"] for r in results]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, f1_scores, width, label="F1 (Macro)", color="#2196F3")
    bars2 = ax.bar(x + width / 2, auc_scores, width, label="AUC-ROC", color="#F44336")

    ax.set_ylabel("Score")
    ax.set_title("Ablation Study — Model Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Ablation comparison saved to {save_path}")


def plot_roc_curves(
    results: list,
    save_path: str = "roc_curves.png"
) -> None:
    """Plot ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for r in results:
        fpr, tpr, _ = roc_curve(r["test_true"], r["test_probs"])
        ax.plot(fpr, tpr, label=f"{r['model']} (AUC={r['auc_roc']:.3f})", linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curves saved to {save_path}")


def plot_tsne_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    n_samples: int = 2000,
    save_path: str = "tsne_embeddings.png"
) -> None:
    """
    Plot t-SNE visualization of node embeddings.

    Args:
        embeddings: Feature matrix [N, D]
        labels: Node labels [N]
        n_samples: Number of samples for t-SNE
        save_path: Path to save figure
    """
    if len(embeddings) > n_samples:
        idx = np.random.choice(len(embeddings), n_samples, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]

    logger.info(f"Running t-SNE on {len(embeddings)} samples...")
    tsne = TSNE(n_components=2, random_state=42, n_iter=500, perplexity=30)
    emb_2d = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        emb_2d[:, 0], emb_2d[:, 1], c=labels, cmap="RdBu",
        alpha=0.6, s=15, edgecolors="none"
    )
    ax.set_title("t-SNE: Node Embeddings (Red=Bot, Blue=Human)")
    plt.colorbar(scatter, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"t-SNE visualization saved to {save_path}")


def plot_attention_graph(
    edge_index: np.ndarray,
    attention_weights: np.ndarray,
    labels: np.ndarray,
    n_display: int = 200,
    n_nodes: int = 0,
    save_path: str = "attention_graph.png"
) -> None:
    """
    Visualize high-attention edges in a subgraph.

    Args:
        edge_index: Edge index tensor [2, E]
        attention_weights: Attention weights [E]
        labels: Node labels [N]
        n_display: Number of top edges to display
        n_nodes: Total number of nodes
        save_path: Path to save figure
    """
    edge_idx_np = edge_index.cpu().numpy() if hasattr(edge_index, "cpu") else edge_index
    attn_np = attention_weights.cpu().numpy() if hasattr(attention_weights, "cpu") else attention_weights

    top_k = min(n_display, len(attn_np))
    top_indices = np.argsort(attn_np)[-top_k:]

    G = nx.DiGraph()
    for e in top_indices:
        src = edge_idx_np[0, e]
        dst = edge_idx_np[1, e]
        G.add_edge(src, dst, weight=attn_np[e])

    node_colors = [
        "#F44336" if (n < len(labels) and labels[n] == 1) else "#2196F3"
        for n in G.nodes()
    ]

    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42, k=0.3)

    edge_weights = [G[u][v]["weight"] * 3 for u, v in G.edges()]
    nx.draw(
        G, pos, ax=ax, node_color=node_colors, node_size=40,
        alpha=0.8, arrows=True, with_labels=False,
        edge_color="orange", width=edge_weights
    )
    ax.set_title("High-Attention Subgraph (Red=Bot, Blue=Human)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Attention graph saved to {save_path}")


def plot_full_dashboard(
    results: list,
    histories: dict,
    save_path: str = "visualization_dashboard.png"
) -> None:
    """Generate a comprehensive visualization dashboard."""
    fig = plt.figure(figsize=(20, 15))
    fig.suptitle("Graph Bot Detection — Visualization Dashboard", fontsize=18, fontweight="bold")

    ax1 = fig.add_subplot(3, 3, 1)
    for name, h in histories.items():
        ax1.plot(h["val_f1"], alpha=0.8, label=name, linewidth=2)
    ax1.set_title("Validation F1 During Training")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("F1 Score")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(3, 3, 2)
    for r, color in zip(results, ["#2196F3", "#F44336"]):
        fpr, tpr, _ = roc_curve(r["test_true"], r["test_probs"])
        ax2.plot(fpr, tpr, color=color, label=f"{r['model']} (AUC={r['auc_roc']:.3f})")
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax2.set_title("ROC Curves")
    ax2.legend()
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(3, 3, 3)
    models = [r["model"] for r in results]
    f1s = [r["f1_macro"] for r in results]
    aucs = [r["auc_roc"] for r in results]
    x = np.arange(len(models))
    width = 0.35
    ax3.bar(x - width / 2, f1s, width, label="F1", color="#2196F3")
    ax3.bar(x + width / 2, aucs, width, label="AUC", color="#F44336")
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, rotation=15)
    ax3.set_ylim(0, 1.0)
    ax3.set_title("Model Comparison")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Full dashboard saved to {save_path}")


if __name__ == "__main__":
    logger.info("Visualization module loaded.")

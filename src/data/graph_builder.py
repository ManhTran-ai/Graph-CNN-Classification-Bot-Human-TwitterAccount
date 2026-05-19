"""
Graph Builder for PyTorch Geometric.
Constructs PyG Data objects from user DataFrames and edge lists.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional, List

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


class GraphBuilder:
    """Builds PyTorch Geometric Data objects from tabular data."""

    def __init__(self, graph_path: str = "./data/graph"):
        self.graph_path = Path(graph_path)
        self.graph_path.mkdir(parents=True, exist_ok=True)

    def build_from_dataframes(
        self,
        users_df: pd.DataFrame,
        node_features: np.ndarray,
        labels: np.ndarray,
        edges_df: Optional[pd.DataFrame] = None,
        train_mask: Optional[np.ndarray] = None,
        val_mask: Optional[np.ndarray] = None,
        test_mask: Optional[np.ndarray] = None,
        user_id_col: str = "user_id"
    ) -> Data:
        """
        Build a PyG Data object from user DataFrame and node features.

        Args:
            users_df: User DataFrame
            node_features: Node feature matrix [N, feature_dim]
            labels: Node labels [N]
            edges_df: Optional edges DataFrame with 'source' and 'target' columns
            train_mask: Boolean array for training nodes
            val_mask: Boolean array for validation nodes
            test_mask: Boolean array for test nodes
            user_id_col: Name of the user ID column

        Returns:
            PyG Data object
        """
        n_nodes = len(users_df)
        logger.info(f"Building graph with {n_nodes} nodes")

        id_to_idx = {uid: idx for idx, uid in enumerate(users_df[user_id_col].tolist())}

        if edges_df is not None and len(edges_df) > 0:
            src_nodes, dst_nodes = [], []
            src_col = self._find_edge_col(edges_df, ["source", "src", "follower_id", "user_id"])
            dst_col = self._find_edge_col(edges_df, ["target", "dst", "followed_id", "friend_id"])

            if src_col and dst_col:
                for _, row in edges_df.iterrows():
                    src_id = row[src_col]
                    dst_id = row[dst_col]
                    if src_id in id_to_idx and dst_id in id_to_idx:
                        src_nodes.append(id_to_idx[src_id])
                        dst_nodes.append(id_to_idx[dst_id])

                edge_index = torch.LongTensor([src_nodes, dst_nodes])
                edge_index = to_undirected(edge_index)
                logger.info(f"Built edges from edges_df: {edge_index.shape[1]} undirected edges")
            else:
                logger.warning("Could not find source/target columns in edges_df. Using self-loops only.")
                edge_index = torch.arange(n_nodes).unsqueeze(0).repeat(2, 1)
        else:
            logger.info("No edges_df provided. Using self-loop graph (fully connected to itself).")
            edge_index = torch.arange(n_nodes).unsqueeze(0).repeat(2, 1)

        x = torch.FloatTensor(node_features)
        y = torch.LongTensor(labels)

        if train_mask is None:
            train_mask = np.zeros(n_nodes, dtype=bool)
        if val_mask is None:
            val_mask = np.zeros(n_nodes, dtype=bool)
        if test_mask is None:
            test_mask = np.zeros(n_nodes, dtype=bool)

        data = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            train_mask=torch.BoolTensor(train_mask),
            val_mask=torch.BoolTensor(val_mask),
            test_mask=torch.BoolTensor(test_mask)
        )

        logger.info(f"Graph built: x={x.shape}, edge_index={edge_index.shape}, y={y.shape}")
        avg_degree = edge_index.shape[1] / n_nodes
        logger.info(f"Average node degree: {avg_degree:.2f}")

        return data

    def _find_edge_col(self, df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        """Find the first matching column name from candidates."""
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in candidates:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        return None

    def save_data(self, data: Data, name: str = "graph_data") -> Path:
        """Save PyG Data object to disk."""
        path = self.graph_path / f"{name}.pt"
        torch.save(data, path)
        logger.info(f"Saved graph data to {path}")
        return path

    def load_data(self, name: str = "graph_data") -> Data:
        """Load PyG Data object from disk."""
        path = self.graph_path / f"{name}.pt"
        data = torch.load(path)
        logger.info(f"Loaded graph data from {path}")
        return data


def build_graph(
    users_df: pd.DataFrame,
    node_features: np.ndarray,
    labels: np.ndarray,
    edges_df: Optional[pd.DataFrame] = None,
    train_mask: Optional[np.ndarray] = None,
    val_mask: Optional[np.ndarray] = None,
    test_mask: Optional[np.ndarray] = None,
    user_id_col: str = "user_id",
    graph_path: str = "./data/graph"
) -> Data:
    """
    Convenience function to build a graph from DataFrames.

    Args:
        users_df: User DataFrame
        node_features: Node feature matrix [N, feature_dim]
        labels: Node labels [N]
        edges_df: Optional edges DataFrame
        train_mask, val_mask, test_mask: Boolean masks
        user_id_col: User ID column name
        graph_path: Path to save graph data

    Returns:
        PyG Data object
    """
    builder = GraphBuilder(graph_path=graph_path)
    return builder.build_from_dataframes(
        users_df=users_df,
        node_features=node_features,
        labels=labels,
        edges_df=edges_df,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        user_id_col=user_id_col
    )


if __name__ == "__main__":
    logger.info("GraphBuilder module loaded. Use build_graph() to create PyG Data objects.")

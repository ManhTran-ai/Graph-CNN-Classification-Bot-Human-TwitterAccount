"""
GCN Baseline Model for Graph CNN Bot Detection.
A simple 2-layer Graph Convolutional Network as baseline comparison.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

logger = logging.getLogger(__name__)


class GCNBaseline(nn.Module):
    """
    2-layer GCN baseline model for node classification.

    Architecture:
        GCNConv(input_dim, hidden_dim=256) → ReLU → Dropout
        GCNConv(256, hidden_dim//2) → ReLU
        Linear(hidden_dim//2, output_dim) → LogSoftmax
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 2,
        dropout: float = 0.5
    ):
        super().__init__()
        self.dropout = dropout

        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim // 2)
        self.classifier = nn.Linear(hidden_dim // 2, output_dim)

        logger.info(
            f"GCNBaseline initialized: input={input_dim}, "
            f"hidden={hidden_dim}, output={output_dim}, dropout={dropout}"
        )

    def forward(self, data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyG Data object with x (node features) and edge_index

        Returns:
            Log softmax output of shape [N, output_dim]
        """
        x, edge_index = data.x, data.edge_index

        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))

        return F.log_softmax(self.classifier(x), dim=1)


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    logger.info("GCNBaseline model defined. Use GCNBaseline(input_dim) to instantiate.")

"""
Hybrid GAT Model for Graph CNN Bot Detection.
Combines BERT text embeddings + user stats with Graph Attention Networks.
"""

import logging
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

logger = logging.getLogger(__name__)


class HybridGAT(nn.Module):
    """
    Hybrid GAT model combining BERT text features with user statistics.

    Architecture:
        Feature Projection: Linear(input_dim, hidden_dim*2) → LayerNorm → ReLU → Dropout
        GAT Layer 1:        GATConv(hidden_dim*2, hidden_dim, heads=8, concat=True) → ELU
        GAT Layer 2:        GATConv(hidden_dim*heads, hidden_dim//2, heads=1, concat=False) → ELU
        Classifier:         Linear(hidden_dim//2, 64) → ReLU → Dropout → Linear(64, output_dim)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 2,
        heads: int = 8,
        dropout: float = 0.6
    ):
        super().__init__()
        self.dropout = dropout
        self._attention_weights = None

        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.gat1 = GATConv(
            hidden_dim * 2,
            hidden_dim,
            heads=heads,
            dropout=dropout,
            concat=True
        )

        self.gat2 = GATConv(
            hidden_dim * heads,
            hidden_dim // 2,
            heads=1,
            concat=False,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, output_dim)
        )

        logger.info(
            f"HybridGAT initialized: input={input_dim}, "
            f"hidden={hidden_dim}, heads={heads}, output={output_dim}"
        )

    def forward(self, data, return_attention: bool = False) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyG Data object with x and edge_index
            return_attention: If True, also capture attention weights for visualization

        Returns:
            Log softmax output of shape [N, output_dim]
        """
        x, edge_index = data.x, data.edge_index

        x = self.feature_proj(x)

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.gat1(x, edge_index))

        x = F.dropout(x, p=self.dropout, training=self.training)

        if return_attention:
            x, (edge_idx, attn_weights) = self.gat2(
                x, edge_index, return_attention_weights=True
            )
            self._attention_weights = (edge_idx, attn_weights)
        else:
            x = self.gat2(x, edge_index)

        x = F.elu(x)

        return F.log_softmax(self.classifier(x), dim=1)

    def get_attention_weights(self):
        """Return cached attention weights from last forward pass with return_attention=True."""
        return self._attention_weights


class GATWithTextBranch(nn.Module):
    """
    Variant of HybridGAT with explicit text and user feature branches.
    This matches the architecture_detail.md diagram more closely.
    """

    def __init__(
        self,
        bert_dim: int = 768,
        user_feat_dim: int = 10,
        hidden_dim: int = 128,
        output_dim: int = 2,
        heads: int = 8,
        dropout: float = 0.6
    ):
        super().__init__()
        self.dropout = dropout
        self._attention_weights = None

        self.text_branch = nn.Sequential(
            nn.Linear(bert_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.user_branch = nn.Sequential(
            nn.Linear(user_feat_dim, 64),
            nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )

        self.gat1 = GATConv(256, hidden_dim, heads=heads, concat=True, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim // 2, heads=1, concat=False, dropout=dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, output_dim)
        )

        logger.info(
            f"GATWithTextBranch: bert={bert_dim}, user={user_feat_dim}, "
            f"hidden={hidden_dim}, heads={heads}"
        )

    def forward(self, data, return_attention: bool = False) -> torch.Tensor:
        """
        Forward pass with separate text and user feature tensors.

        Args:
            data: PyG Data object with x (combined features), or tuple (text_features, user_features)
            return_attention: Capture attention weights for visualization

        Returns:
            Log softmax output of shape [N, output_dim]
        """
        if isinstance(data, tuple):
            text_feat, user_feat, edge_index = data
        else:
            x = data.x
            edge_index = data.edge_index
            text_feat = x[:, :768]
            user_feat = x[:, 768:]

        text_emb = self.text_branch(text_feat)
        user_emb = self.user_branch(user_feat)
        fused = self.fusion(torch.cat([text_emb, user_emb], dim=1))

        fused = F.dropout(fused, p=self.dropout, training=self.training)
        fused = F.elu(self.gat1(fused, edge_index))

        fused = F.dropout(fused, p=self.dropout, training=self.training)

        if return_attention:
            fused, (edge_idx, attn_weights) = self.gat2(
                fused, edge_index, return_attention_weights=True
            )
            self._attention_weights = (edge_idx, attn_weights)
        else:
            fused = self.gat2(fused, edge_index)

        fused = F.elu(fused)

        return F.log_softmax(self.classifier(fused), dim=1)

    def get_attention_weights(self):
        return self._attention_weights


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    logger.info("HybridGAT and GATWithTextBranch models defined.")

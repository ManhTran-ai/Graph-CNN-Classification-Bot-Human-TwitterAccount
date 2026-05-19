"""
Trainer for Graph CNN Bot Detection.
Handles the full training loop with early stopping and learning rate scheduling.
"""

import os
import copy
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import f1_score, accuracy_score
import numpy as np

from src.training.evaluator import evaluate_model

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to terminate training when validation metric plateaus."""

    def __init__(self, patience: int = 20, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state: Optional[Dict[str, torch.Tensor]] = None

    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_state = copy.deepcopy(model.state_dict())
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        return False


def train_model(
    model: nn.Module,
    data: Any,
    epochs: int = 200,
    lr: float = 0.005,
    weight_decay: float = 5e-4,
    patience: int = 20,
    model_name: str = "model",
    device: Optional[str] = None,
    save_dir: str = "./data/graph"
) -> Tuple[nn.Module, Dict[str, list]]:
    """
    Train a GNN model for node classification with early stopping.

    Args:
        model: PyTorch model to train
        data: PyG Data object with train_mask, val_mask, y
        epochs: Maximum number of training epochs
        lr: Learning rate
        weight_decay: L2 regularization
        patience: Early stopping patience (epochs without improvement)
        model_name: Name for saving the best model checkpoint
        device: Device to train on ("cuda" or "cpu")
        save_dir: Directory to save model checkpoints

    Returns:
        Tuple of (best_model, history_dict)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    model = model.to(device)
    data = data.to(device)

    logger.info(f"Training on device: {device}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-5, mode="max"
    )

    early_stopping = EarlyStopping(patience=patience, mode="max")

    history = {
        "train_loss": [],
        "val_f1": [],
        "val_acc": [],
        "lr": []
    }

    train_mask = data.train_mask
    val_mask = data.val_mask

    logger.info(f"Starting training: {epochs} epochs max, patience={patience}")
    logger.info(f"Train nodes: {train_mask.sum().item()}, Val nodes: {val_mask.sum().item()}")

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        out = model(data)
        loss = F.nll_loss(out[train_mask], data.y[train_mask])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        val_f1, val_acc, _, _ = evaluate_model(model, data, val_mask, device=device)

        history["train_loss"].append(loss.item())
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        scheduler.step(val_f1)

        should_stop = early_stopping(val_f1, model)

        if (epoch + 1) % 10 == 0:
            logger.info(
                f"Epoch {epoch+1:3d}/{epochs} | "
                f"Loss: {loss.item():.4f} | "
                f"Val F1: {val_f1:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.6f}"
            )

        if should_stop:
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

    model.load_state_dict(early_stopping.best_state)

    save_path = Path(save_dir) / f"best_{model_name}.pt"
    torch.save(early_stopping.best_state, save_path)
    logger.info(f"Best model saved to {save_path} (Val F1: {early_stopping.best_score:.4f})")

    return model, history


def train_with_class_weights(
    model: nn.Module,
    data: Any,
    epochs: int = 200,
    lr: float = 0.005,
    weight_decay: float = 5e-4,
    patience: int = 20,
    model_name: str = "model",
    device: Optional[str] = None,
    save_dir: str = "./data/graph"
) -> Tuple[nn.Module, Dict[str, list]]:
    """
    Train with class-weighted loss to handle imbalanced datasets.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    model = model.to(device)
    data = data.to(device)

    labels = data.y[data.train_mask].cpu().numpy()
    n_pos = (labels == 1).sum()
    n_neg = (labels == 0).sum()
    pos_weight = torch.FloatTensor([n_neg / n_pos]).to(device)

    logger.info(f"Class weights: pos_weight={pos_weight.item():.4f} (neg/pos ratio)")

    criterion = nn.CrossEntropyLoss(weight=1.0 / pos_weight)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-5, mode="max"
    )

    early_stopping = EarlyStopping(patience=patience, mode="max")

    history = {
        "train_loss": [],
        "val_f1": [],
        "val_acc": []
    }

    train_mask = data.train_mask
    val_mask = data.val_mask

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        out = model(data)
        loss = criterion(out[train_mask], data.y[train_mask])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        val_f1, val_acc, _, _ = evaluate_model(model, data, val_mask, device=device)

        history["train_loss"].append(loss.item())
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        scheduler.step(val_f1)

        should_stop = early_stopping(val_f1, model)

        if (epoch + 1) % 10 == 0:
            logger.info(
                f"Epoch {epoch+1:3d} | "
                f"Loss: {loss.item():.4f} | "
                f"Val F1: {val_f1:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

        if should_stop:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(early_stopping.best_state)
    save_path = Path(save_dir) / f"best_{model_name}.pt"
    torch.save(early_stopping.best_state, save_path)

    return model, history


if __name__ == "__main__":
    logger.info("Trainer module loaded. Use train_model() to train GNN models.")

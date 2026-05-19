"""
Evaluator for Graph CNN Bot Detection.
Provides comprehensive metrics and evaluation utilities.
"""

import logging
from typing import Dict, Tuple, Any, Optional

import torch
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)

logger = logging.getLogger(__name__)


def evaluate_model(
    model: torch.nn.Module,
    data: Any,
    mask: torch.Tensor,
    device: Optional[str] = None
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluate a model on a given node mask.

    Args:
        model: Trained PyTorch model
        data: PyG Data object
        mask: Boolean mask indicating which nodes to evaluate
        device: Device to run evaluation on

    Returns:
        Tuple of (f1_macro, accuracy, predictions, probabilities)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model = model.to(device)
    data = data.to(device)

    with torch.no_grad():
        out = model(data)
        probs = torch.exp(out)
        pred = out.argmax(dim=1)

    pred_np = pred[mask].cpu().numpy()
    true_np = data.y[mask].cpu().numpy()
    prob_np = probs[mask, 1].cpu().numpy()

    f1 = f1_score(true_np, pred_np, average="macro")
    acc = accuracy_score(true_np, pred_np)

    return f1, acc, pred_np, prob_np


def full_evaluation(
    model: torch.nn.Module,
    data: Any,
    mask: torch.Tensor,
    model_name: str = "Model",
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Perform full evaluation with all metrics and return results dict.

    Args:
        model: Trained PyTorch model
        data: PyG Data object
        mask: Boolean mask for evaluation nodes
        model_name: Name of the model for reporting
        device: Device to run on

    Returns:
        Dictionary containing all metrics and predictions
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model = model.to(device)
    data = data.to(device)

    with torch.no_grad():
        out = model(data)
        probs = torch.exp(out)
        pred = out.argmax(dim=1)

    pred_np = pred[mask].cpu().numpy()
    true_np = data.y[mask].cpu().numpy()
    prob_np = probs[mask, 1].cpu().numpy()

    logger.info(f"\n{'='*60}")
    logger.info(f"  {model_name} — Evaluation")
    logger.info(f"{'='*60}")

    logger.info("\n" + classification_report(
        true_np, pred_np, target_names=["Human/Real", "Bot/Fake"]
    ))

    auc = roc_auc_score(true_np, prob_np)
    f1_macro = f1_score(true_np, pred_np, average="macro")
    f1_weighted = f1_score(true_np, pred_np, average="weighted")
    precision = precision_score(true_np, pred_np, average="macro")
    recall = recall_score(true_np, pred_np, average="macro")

    logger.info(f"AUC-ROC:      {auc:.4f}")
    logger.info(f"F1 (macro):   {f1_macro:.4f}")
    logger.info(f"F1 (weighted):{f1_weighted:.4f}")
    logger.info(f"Precision:    {precision:.4f}")
    logger.info(f"Recall:       {recall:.4f}")

    cm = confusion_matrix(true_np, pred_np)

    return {
        "model": model_name,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "auc_roc": auc,
        "precision": precision,
        "recall": recall,
        "test_pred": pred_np,
        "test_true": true_np,
        "test_probs": prob_np,
        "confusion_matrix": cm
    }


def compare_models(
    results: list,
) -> Dict[str, Any]:
    """
    Compare multiple model evaluation results.

    Args:
        results: List of result dicts from full_evaluation()

    Returns:
        Summary dictionary
    """
    logger.info(f"\n{'='*70}")
    logger.info("  MODEL COMPARISON SUMMARY")
    logger.info(f"{'='*70}")
    logger.info(f"{'Model':<25} {'F1 (Macro)':<15} {'AUC-ROC':<10} {'Precision':<12} {'Recall':<10}")
    logger.info("-" * 70)

    best_f1 = 0
    best_model = None

    for r in results:
        logger.info(
            f"{r['model']:<25} {r['f1_macro']:<15.4f} {r['auc_roc']:<10.4f} "
            f"{r['precision']:<12.4f} {r['recall']:<10.4f}"
        )
        if r["f1_macro"] > best_f1:
            best_f1 = r["f1_macro"]
            best_model = r["model"]

    logger.info("=" * 70)
    logger.info(f"  Best model: {best_model} (F1={best_f1:.4f})")

    return {
        "best_model": best_model,
        "best_f1": best_f1,
        "all_results": results
    }


if __name__ == "__main__":
    logger.info("Evaluator module loaded. Use full_evaluation() for comprehensive metrics.")

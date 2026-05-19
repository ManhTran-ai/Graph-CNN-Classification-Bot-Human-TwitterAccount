"""
Main orchestrator for Graph CNN Bot Detection.
Runs the full pipeline: download -> preprocess -> build graph -> train -> evaluate.
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

import yaml
import torch

from src.data.downloader import download_dataset
from src.data.preprocessor import (
    load_raw_data, clean_tweet, detect_label_column, detect_user_id_column,
    engineer_user_features, create_train_val_test_masks, run_eda, encode_labels
)
from src.data.graph_builder import GraphBuilder
from src.models.text_encoder import BERTEncoder
from src.models.gcn_model import GCNBaseline, count_parameters as gcn_params
from src.models.gat_model import HybridGAT, count_parameters as gat_params
from src.training.trainer import train_model, train_with_class_weights
from src.training.evaluator import full_evaluation, compare_models
from src.visualization.graph_viz import (
    plot_eda_dashboard, plot_training_curves, plot_confusion_matrices,
    plot_roc_curves, plot_full_dashboard
)
from src.visualization.attention_viz import plot_attention_heatmap, plot_attention_subgraph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "./configs/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_pipeline(
    dataset_slug: str,
    raw_path: str = "./data/raw",
    processed_path: str = "./data/processed",
    graph_path: str = "./data/graph",
    bert_model: str = "bert-base-uncased",
    hidden_dim: int = 256,
    gat_heads: int = 8,
    dropout: float = 0.6,
    epochs: int = 200,
    lr: float = 0.005,
    weight_decay: float = 5e-4,
    patience: int = 20,
    batch_size: int = 32,
    device: Optional[str] = None,
    api_key_path: Optional[str] = None,
    skip_download: bool = False,
    skip_bert: bool = False,
    use_class_weights: bool = True,
    output_dir: str = "./outputs"
) -> Dict[str, Any]:
    """
    Run the full Graph CNN Bot Detection pipeline.

    Args:
        dataset_slug: Kaggle dataset slug
        raw_path: Path to raw data directory
        processed_path: Path to processed data directory
        graph_path: Path to save graph data
        bert_model: BERT model name
        hidden_dim: Hidden dimension for GCN/GAT
        gat_heads: Number of attention heads for GAT
        dropout: Dropout rate
        epochs: Maximum training epochs
        lr: Learning rate
        weight_decay: L2 regularization weight
        patience: Early stopping patience
        batch_size: BERT encoding batch size
        device: Device ("cuda" or "cpu")
        api_key_path: Path to Kaggle API key
        skip_download: Skip Kaggle download step
        skip_bert: Skip BERT encoding (use cached embeddings)
        use_class_weights: Use class-weighted loss for imbalanced data
        output_dir: Directory for output plots

    Returns:
        Dictionary containing all results and trained models
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plots_path = output_path / "plots"
    plots_path.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("GRAPH CNN BOT DETECTION — FULL PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Dataset: {dataset_slug}")

    Path(raw_path).mkdir(parents=True, exist_ok=True)
    Path(processed_path).mkdir(parents=True, exist_ok=True)
    Path(graph_path).mkdir(parents=True, exist_ok=True)

    # --- Step 1: Download Dataset ---
    dataset_path = Path(raw_path)
    if not skip_download:
        logger.info("\n[STEP 1] Downloading dataset from Kaggle...")
        try:
            dataset_path = download_dataset(
                dataset_slug=dataset_slug,
                raw_path=raw_path,
                api_key_path=api_key_path
            )
        except Exception as e:
            logger.error(f"Download failed: {e}")
            logger.info("Please download manually and place in ./data/raw/")
    else:
        logger.info("\n[STEP 1] Skipping download (using existing data)")

    # --- Step 2: Load and Explore Data ---
    logger.info("\n[STEP 2] Loading raw data...")
    users_df, edges_df = load_raw_data(raw_path)

    logger.info("\n[STEP 3] Running EDA...")
    run_eda(users_df, edges_df)

    plot_eda_dashboard(
        users_df, edges_df,
        label_col=detect_label_column(users_df),
        save_path=str(plots_path / "eda_visualization.png")
    )

    # --- Step 4: Feature Engineering ---
    logger.info("\n[STEP 4] Feature Engineering...")
    label_col = detect_label_column(users_df)
    user_id_col = detect_user_id_column(users_df)

    if label_col is None:
        raise ValueError("Could not detect label column. Please check your dataset.")

    user_features, feature_names, scaler = engineer_user_features(users_df)

    # Encode labels (handles human/bot -> 0/1 conversion)
    labels_np, label_col = encode_labels(users_df, label_col=label_col)

    # Text cleaning - use 'description' field for Twitter Human-Bots Dataset
    text_col = None
    for col in users_df.columns:
        if col.lower() in ["text", "tweet", "tweets", "content", "status_text",
                           "description", "bio"]:
            text_col = col
            break

    if text_col:
        logger.info(f"Using text column: '{text_col}'")
        cleaned_texts = [clean_tweet(str(t)) for t in users_df[text_col].tolist()]
    else:
        logger.warning("No text column found. Using placeholder texts.")
        cleaned_texts = ["[no text]" for _ in range(len(users_df))]

    # --- Step 5: BERT Encoding ---
    if skip_bert:
        logger.info("\n[STEP 5] Skipping BERT encoding (looking for cached embeddings)...")
        bert_cache = Path(processed_path) / "node_features.pt"
        if bert_cache.exists():
            node_features = torch.load(bert_cache)
        else:
            logger.warning("No cached embeddings found. Encoding now...")
            skip_bert = False

    if not skip_bert:
        logger.info("\n[STEP 5] Encoding texts with BERT...")
        encoder = BERTEncoder(
            model_name=bert_model,
            batch_size=batch_size,
            cache_path=processed_path,
            device=device
        )

        node_features = encoder.encode_with_concat(
            texts=cleaned_texts,
            user_features=user_features,
            cache_name="node_features"
        )

    # labels_np already set via encode_labels() above

    # --- Step 6: Graph Construction ---
    logger.info("\n[STEP 6] Building PyG Graph...")
    labels_tensor = torch.LongTensor(labels_np)

    n_nodes = len(users_df)
    train_mask, val_mask, test_mask = create_train_val_test_masks(n_nodes)

    builder = GraphBuilder(graph_path=graph_path)
    data = builder.build_from_dataframes(
        users_df=users_df,
        node_features=node_features.numpy() if hasattr(node_features, "numpy") else node_features,
        labels=labels_np,
        edges_df=edges_df,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        user_id_col=user_id_col
    )

    data.validate(raise_on_error=True)
    builder.save_data(data, "graph_data")

    # --- Step 7: Model Initialization ---
    logger.info("\n[STEP 7] Initializing Models...")
    input_dim = data.x.shape[1]

    gcn_model = GCNBaseline(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=2,
        dropout=dropout
    )
    logger.info(f"GCN Baseline: {gcn_params(gcn_model):,} parameters")

    gat_model = HybridGAT(
        input_dim=input_dim,
        hidden_dim=hidden_dim // 2,
        output_dim=2,
        heads=gat_heads,
        dropout=dropout
    )
    logger.info(f"Hybrid GAT: {gat_params(gat_model):,} parameters")

    # --- Step 8: Training ---
    logger.info("\n[STEP 8] Training Models...")
    train_fn = train_with_class_weights if use_class_weights else train_model

    logger.info("=" * 40)
    logger.info("Training GCN Baseline...")
    gcn_model, gcn_history = train_fn(
        model=gcn_model,
        data=data,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        model_name="gcn",
        device=device,
        save_dir=graph_path
    )

    logger.info("=" * 40)
    logger.info("Training Hybrid GAT...")
    gat_model, gat_history = train_fn(
        model=gat_model,
        data=data,
        epochs=epochs,
        lr=lr * 0.5,
        weight_decay=weight_decay,
        patience=patience,
        model_name="gat",
        device=device,
        save_dir=graph_path
    )

    plot_training_curves(gcn_history, save_path=str(plots_path / "gcn_training.png"))
    plot_training_curves(gat_history, save_path=str(plots_path / "gat_training.png"))

    # --- Step 9: Evaluation ---
    logger.info("\n[STEP 9] Evaluating Models...")
    gcn_results = full_evaluation(gcn_model, data, data.test_mask, "GCN Baseline", device=device)
    gat_results = full_evaluation(gat_model, data, data.test_mask, "Hybrid GAT", device=device)

    plot_confusion_matrices([gcn_results, gat_results], save_path=str(plots_path / "confusion_matrices.png"))
    plot_roc_curves([gcn_results, gat_results], save_path=str(plots_path / "roc_curves.png"))
    plot_full_dashboard(
        [gcn_results, gat_results],
        {"GCN": gcn_history, "GAT": gat_history},
        save_path=str(plots_path / "dashboard.png")
    )

    # --- Step 10: Attention Visualization ---
    logger.info("\n[STEP 10] Visualizing Attention Weights (GAT)...")
    plot_attention_heatmap(gat_model, data, save_path=str(plots_path / "attention_heatmap.png"))
    plot_attention_subgraph(gat_model, data, n_display=200, labels=data.y,
                            save_path=str(plots_path / "attention_subgraph.png"))

    # --- Step 11: Summary ---
    summary = compare_models([gcn_results, gat_results])
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Best model: {summary['best_model']} (F1={summary['best_f1']:.4f})")
    logger.info(f"Plots saved to: {plots_path}")

    return {
        "data": data,
        "gcn_model": gcn_model,
        "gat_model": gat_model,
        "gcn_history": gcn_history,
        "gat_history": gat_history,
        "gcn_results": gcn_results,
        "gat_results": gat_results,
        "summary": summary
    }


def main():
    parser = argparse.ArgumentParser(description="Graph CNN Bot Detection Pipeline")

    parser.add_argument("--config", type=str, default="./configs/config.yaml",
                       help="Path to config YAML file")
    parser.add_argument("--dataset", type=str, default=None,
                       help="Kaggle dataset slug (overrides config)")
    parser.add_argument("--skip-download", action="store_true",
                       help="Skip dataset download")
    parser.add_argument("--skip-bert", action="store_true",
                       help="Skip BERT encoding (use cached)")
    parser.add_argument("--epochs", type=int, default=None,
                       help="Training epochs (overrides config)")
    parser.add_argument("--device", type=str, default=None,
                       choices=["cuda", "cpu"],
                       help="Device to use")
    parser.add_argument("--no-class-weights", action="store_true",
                       help="Disable class-weighted loss")
    parser.add_argument("--api-key", type=str, default=None,
                       help="Path to kaggle.json")

    args = parser.parse_args()

    if os.path.exists(args.config):
        config = load_config(args.config)
        dataset_slug = args.dataset or config.get("kaggle", {}).get("dataset", "")
        raw_path = config.get("data", {}).get("raw_path", "./data/raw")
        processed_path = config.get("data", {}).get("processed_path", "./data/processed")
        graph_path = config.get("data", {}).get("graph_path", "./data/graph")
        bert_model = config.get("model", {}).get("bert_model", "bert-base-uncased")
        hidden_dim = config.get("model", {}).get("hidden_dim", 256)
        gat_heads = config.get("model", {}).get("gat_heads", 8)
        dropout = config.get("model", {}).get("dropout", 0.6)
        epochs = args.epochs or config.get("training", {}).get("epochs", 200)
        lr = config.get("training", {}).get("lr", 0.005)
        weight_decay = config.get("training", {}).get("weight_decay", 5e-4)
        patience = config.get("training", {}).get("early_stopping_patience", 20)
        batch_size = config.get("training", {}).get("batch_size", 32)
        api_key = args.api_key or config.get("kaggle", {}).get("api_key_path")
    else:
        dataset_slug = args.dataset or "m迟到pkaggle/twitter-user-propaganda-detection"
        raw_path = "./data/raw"
        processed_path = "./data/processed"
        graph_path = "./data/graph"
        bert_model = "bert-base-uncased"
        hidden_dim = 256
        gat_heads = 8
        dropout = 0.6
        epochs = args.epochs or 200
        lr = 0.005
        weight_decay = 5e-4
        patience = 20
        batch_size = 32
        api_key = args.api_key

    run_pipeline(
        dataset_slug=dataset_slug,
        raw_path=raw_path,
        processed_path=processed_path,
        graph_path=graph_path,
        bert_model=bert_model,
        hidden_dim=hidden_dim,
        gat_heads=gat_heads,
        dropout=dropout,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        batch_size=batch_size,
        device=args.device,
        api_key_path=api_key,
        skip_download=args.skip_download,
        skip_bert=args.skip_bert,
        use_class_weights=not args.no_class_weights
    )


if __name__ == "__main__":
    main()

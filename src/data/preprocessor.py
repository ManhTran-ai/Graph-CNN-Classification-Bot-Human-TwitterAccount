"""
Data Preprocessor for Graph CNN Bot Detection.
Handles data loading, text cleaning, feature engineering, and EDA.
"""

import os
import re
import logging
import warnings
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def load_raw_data(raw_path: str) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Load raw data from the downloaded Kaggle dataset directory.

    Args:
        raw_path: Path to the raw data directory

    Returns:
        Tuple of (users_df, edges_df). edges_df may be None if not found.
    """
    raw_path = Path(raw_path)
    logger.info(f"Loading data from {raw_path}")

    users_df = None
    edges_df = None

    for root, _, files in os.walk(raw_path):
        for fname in files:
            fpath = Path(root) / fname
            fsize = fpath.stat().st_size / (1024 * 1024)
            logger.info(f"  Found file: {fpath} ({fsize:.2f} MB)")

            try:
                if fname.endswith(".csv"):
                    df = pd.read_csv(fpath, low_memory=False)
                    fname_lower = fname.lower()

                    # Twitter Human-Bots Dataset (primary dataset)
                    if "twitter_human_bots" in fname_lower or "human_bots" in fname_lower:
                        if users_df is None:
                            users_df = df
                            logger.info(f"  -> Loaded Twitter Human-Bots Dataset: {df.shape}")
                    elif "user" in fname_lower or "account" in fname_lower or "bot" in fname_lower:
                        if users_df is None:
                            users_df = df
                            logger.info(f"  -> Loaded as users_df: {df.shape}")
                    elif "edge" in fname_lower or "graph" in fname_lower or "relation" in fname_lower:
                        if edges_df is None:
                            edges_df = df
                            logger.info(f"  -> Loaded as edges_df: {df.shape}")
                    elif "tweet" in fname_lower or "post" in fname_lower or "status" in fname_lower:
                        if users_df is None:
                            users_df = df
                            logger.info(f"  -> Loaded as users_df (tweet file): {df.shape}")
                    elif users_df is None:
                        users_df = df
                        logger.info(f"  -> Loaded as users_df (default): {df.shape}")

                elif fname.endswith(".json"):
                    df = pd.read_json(fpath, lines=True, low_memory=False)
                    if users_df is None:
                        users_df = df
                        logger.info(f"  -> Loaded JSON as users_df: {df.shape}")

            except Exception as e:
                logger.warning(f"  -> Failed to load {fname}: {e}")

    if users_df is None:
        raise FileNotFoundError(
            f"No CSV/JSON files found in {raw_path}. "
            "Please check the dataset directory."
        )

    logger.info(f"Final: users_df={users_df.shape}, edges_df={edges_df.shape}")
    return users_df, edges_df


def clean_tweet(text: Any) -> str:
    """
    Clean and normalize tweet text.

    Args:
        text: Raw text (can be any type)

    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        return ""

    text = re.sub(r"http\S+", "[URL]", text)
    text = re.sub(r"@\w+", "[USER]", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"&\w+;", "", text)
    text = re.sub(r"[^\w\s@#\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text[:512]


def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    """
    Detect the label column in a DataFrame.
    Supports: label, bot, is_bot, account_type, human, spam, is_fake, class, target, etc.
    """
    label_candidates = [
        "label", "bot", "is_bot", "is_human", "human", "spam",
        "is_spam", "is_fake", "fake", "class", "target", "ground_truth",
        "account_type", "user_type", "type"
    ]

    for col in df.columns:
        if col.lower().strip() in label_candidates:
            logger.info(f"Detected label column: '{col}'")
            return col

    for col in df.columns:
        col_lower = col.lower()
        if "label" in col_lower or "bot" in col_lower or "class" in col_lower:
            logger.info(f"Detected label column: '{col}'")
            return col

    return None


def detect_user_id_column(df: pd.DataFrame) -> Optional[str]:
    """Detect the user ID column."""
    id_candidates = ["user_id", "id", "author_id", "screen_name", "username", "account_id"]

    for col in df.columns:
        if col.lower().strip() in id_candidates:
            return col

    for col in df.columns:
        col_lower = col.lower()
        if col_lower in id_candidates or "_id" in col_lower:
            return col

    return df.columns[0]


def encode_labels(
    df: pd.DataFrame,
    label_col: Optional[str] = None
) -> Tuple[np.ndarray, int]:
    """
    Encode string labels (human/bot) to binary (0/1).

    Supports:
        - "human" -> 0, "bot" -> 1
        - "real" -> 0, "fake" -> 1
        - 0/1 already numeric -> pass through

    Args:
        df: User DataFrame
        label_col: Name of the label column

    Returns:
        Tuple of (encoded_labels, label_col_name)
    """
    if label_col is None:
        label_col = detect_label_column(df)

    if label_col is None:
        raise ValueError("Could not detect label column in dataset.")

    raw_labels = df[label_col]

    if raw_labels.dtype == object or raw_labels.dtype.name == "category":
        logger.info(f"Encoding string labels from column '{label_col}'")

        label_map: Dict[str, int] = {}
        for val in raw_labels.unique():
            val_lower = str(val).lower().strip()
            if val_lower in ("human", "real", "0", "not bot", "false"):
                label_map[str(val)] = 0
            elif val_lower in ("bot", "fake", "1", "spam", "true"):
                label_map[str(val)] = 1
            else:
                logger.warning(f"Unknown label value '{val}' — defaulting to 0")
                label_map[str(val)] = 0

        logger.info(f"Label encoding map: {label_map}")
        encoded = raw_labels.map(label_map).values.astype(np.int64)
    else:
        logger.info(f"Labels already numeric (column '{label_col}'), using as-is")
        encoded = raw_labels.values.astype(np.int64)

    return encoded, label_col


def engineer_user_features(
    df: pd.DataFrame,
    scaler: Optional[MinMaxScaler] = None,
    fit_scaler: bool = True
) -> Tuple[np.ndarray, List[str], MinMaxScaler]:
    """
    Extract and normalize user statistical features.

    Supports Twitter Human-Bots Dataset columns:
        - followers_count, friends_count, statuses_count
        - favourites_count, listed_count
        - verified, default_profile, default_profile_image
        - geo_enabled, average_tweets_per_day, account_age_days

    Args:
        df: User DataFrame
        scaler: Optional pre-fitted MinMaxScaler
        fit_scaler: Whether to fit the scaler on this data

    Returns:
        Tuple of (feature_array, feature_names, scaler)
    """
    features = {}
    df = df.copy()

    # Column name mapping for common variations
    col_map = {
        "followers_count": ["followers_count", "followers", "follower_count"],
        "friends_count": ["friends_count", "friends", "following_count", "following"],
        "statuses_count": ["statuses_count", "tweet_count", "status_count", "posts_count"],
        "favourites_count": ["favourites_count", "likes_count", "favorites_count"],
        "listed_count": ["listed_count", "lists_count"],
        "verified": ["verified", "is_verified"],
        "default_profile": ["default_profile", "is_default_profile"],
        "default_profile_image": ["default_profile_image", "is_default_profile_image"],
        "geo_enabled": ["geo_enabled", "is_geo_enabled"],
        "average_tweets_per_day": ["average_tweets_per_day", "avg_tweets_per_day", "tweets_per_day"],
        "account_age_days": ["account_age_days", "account_age"],
    }

    for target, candidates in col_map.items():
        for cand in candidates:
            if cand in df.columns:
                features[target] = df[cand]
                break

    if "followers_count" in features:
        features["followers_count"] = features["followers_count"].fillna(0).clip(0, 1e6)
        features["log_followers"] = np.log1p(features["followers_count"])

    if "friends_count" in features:
        features["friends_count"] = features["friends_count"].fillna(0).clip(0, 1e6)
        features["log_friends"] = np.log1p(features["friends_count"])

    if "statuses_count" in features:
        features["statuses_count"] = features["statuses_count"].fillna(0).clip(0, 1e6)
        features["log_statuses"] = np.log1p(features["statuses_count"])

    if "followers_count" in features and "friends_count" in features:
        ff_ratio = features["followers_count"] / (features["friends_count"] + 1)
        features["ff_ratio"] = ff_ratio.clip(0, 1000)

    if "favourites_count" in features:
        features["favourites_count"] = features["favourites_count"].fillna(0).clip(0, 1e6)
        features["log_favorites"] = np.log1p(features["favourites_count"])

    if "listed_count" in features:
        features["listed_count"] = features["listed_count"].fillna(0).clip(0, 1e6)
        features["log_listed"] = np.log1p(features["listed_count"])

    if "verified" in features:
        features["verified"] = features["verified"].fillna(0).astype(float)

    if "default_profile" in features:
        features["default_profile"] = features["default_profile"].fillna(0).astype(float)

    if "default_profile_image" in features:
        features["default_profile_image"] = features["default_profile_image"].fillna(0).astype(float)

    if "geo_enabled" in features:
        features["geo_enabled"] = features["geo_enabled"].fillna(0).astype(float)

    # Twitter Human-Bots Dataset specific: normalize if present
    if "average_tweets_per_day" in features:
        features["average_tweets_per_day"] = (
            features["average_tweets_per_day"].fillna(0).clip(0, 10000)
        )

    if "account_age_days" in features:
        features["account_age_days"] = (
            features["account_age_days"].fillna(0).clip(0, 3650)  # max ~10 years
        )

    # Derived features
    if "followers_count" in features and "friends_count" in features:
        ff_ratio = features["followers_count"] / (features["friends_count"] + 1)
        features["ff_ratio"] = ff_ratio.clip(0, 1000)

    if "statuses_count" in features and "account_age_days" in features:
        tweets_per_age = features["statuses_count"] / (features["account_age_days"] + 1)
        features["tweets_per_age"] = tweets_per_age.clip(0, 100)

    if "followers_count" in features and "listed_count" in features:
        followers_per_listed = features["followers_count"] / (features["listed_count"] + 1)
        features["followers_per_listed"] = followers_per_listed.clip(0, 1e6)

    feature_df = pd.DataFrame(features)
    feature_names = list(feature_df.columns)

    if fit_scaler:
        scaler = MinMaxScaler()
        feature_df[feature_names] = scaler.fit_transform(feature_df[feature_names])
    else:
        assert scaler is not None, "scaler must be provided when fit_scaler=False"
        feature_df[feature_names] = scaler.transform(feature_df[feature_names])

    logger.info(f"Engineered {len(feature_names)} user features: {feature_names}")
    return feature_df.values.astype(np.float32), feature_names, scaler


def create_train_val_test_masks(
    n_nodes: int,
    ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create stratified train/val/test boolean masks.

    Args:
        n_nodes: Total number of nodes
        ratios: Tuple of (train_ratio, val_ratio, test_ratio)
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (train_mask, val_mask, test_mask) as boolean arrays
    """
    np.random.seed(random_seed)
    indices = np.random.permutation(n_nodes)

    train_ratio, val_ratio, test_ratio = ratios
    train_end = int(train_ratio * n_nodes)
    val_end = int((train_ratio + val_ratio) * n_nodes)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    train_mask = np.zeros(n_nodes, dtype=bool)
    val_mask = np.zeros(n_nodes, dtype=bool)
    test_mask = np.zeros(n_nodes, dtype=bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    logger.info(
        f"Masks created: train={train_mask.sum()}, "
        f"val={val_mask.sum()}, test={test_mask.sum()}"
    )
    return train_mask, val_mask, test_mask


def run_eda(users_df: pd.DataFrame, edges_df: Optional[pd.DataFrame] = None) -> None:
    """
    Run exploratory data analysis and print summary statistics.
    """
    logger.info("=" * 60)
    logger.info("EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 60)

    logger.info(f"Dataset shape: {users_df.shape}")
    logger.info(f"Columns: {users_df.columns.tolist()}")

    label_col = detect_label_column(users_df)
    if label_col:
        label_counts = users_df[label_col].value_counts()
        logger.info(f"\nLabel distribution:\n{label_counts}")

        if hasattr(label_counts, "index") and len(label_counts) == 2:
            imbalance_ratio = max(label_counts) / min(label_counts)
            logger.info(f"Imbalance ratio: {imbalance_ratio:.2f}")

    numeric_cols = users_df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        logger.info(f"\nNumeric columns: {numeric_cols}")
        logger.info(f"\nNumeric summary:\n{users_df[numeric_cols].describe()}")

    if edges_df is not None:
        logger.info(f"\nEdges shape: {edges_df.shape}")
        logger.info(f"Edges columns: {edges_df.columns.tolist()}")
        logger.info(f"\nEdges head:\n{edges_df.head()}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-path", type=str, default="./data/raw")
    args = parser.parse_args()

    users_df, edges_df = load_raw_data(args.raw_path)
    run_eda(users_df, edges_df)

    label_col = detect_label_column(users_df)
    user_id_col = detect_user_id_column(users_df)
    features, names, scaler = engineer_user_features(users_df)

    logger.info(f"\nFeature matrix shape: {features.shape}")
    logger.info(f"Features: {names}")

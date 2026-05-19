"""
BERT Text Encoder for Graph CNN Bot Detection.
Encodes tweet texts using a frozen BERT model and caches embeddings to disk.
"""

import os
import logging
from pathlib import Path
from typing import List, Optional

import torch
import numpy as np
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertModel
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


class TweetDataset(Dataset):
    """Dataset wrapper for batch BERT tokenization."""

    def __init__(self, texts: List[str], tokenizer: BertTokenizer, max_length: int = 128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        return self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )


class BERTEncoder:
    """
    Wraps a frozen BERT model to encode texts into dense embeddings.
    Caches embeddings to avoid re-encoding on subsequent runs.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        max_length: int = 128,
        batch_size: int = 32,
        cache_path: str = "./data/processed",
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache_path = Path(cache_path)
        self.cache_path.mkdir(parents=True, exist_ok=True)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Initializing BERT encoder with model={model_name}, device={self.device}")

        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad = False

        logger.info("BERT encoder initialized (frozen weights)")

    def encode(
        self,
        texts: List[str],
        cache_name: Optional[str] = None
    ) -> torch.Tensor:
        """
        Encode a list of texts into BERT embeddings.

        Args:
            texts: List of text strings
            cache_name: Optional name to cache embeddings to disk

        Returns:
            Tensor of shape [N, 768] containing [CLS] token embeddings
        """
        if cache_name:
            cache_file = self.cache_path / f"bert_embeddings_{cache_name}.pt"
            if cache_file.exists():
                logger.info(f"Loading cached embeddings from {cache_file}")
                return torch.load(cache_file)

        logger.info(f"Encoding {len(texts)} texts with BERT (batch_size={self.batch_size})")

        all_embeddings = []

        for i in tqdm(range(0, len(texts), self.batch_size), desc="BERT Encoding"):
            batch_texts = texts[i : i + self.batch_size]

            inputs = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                cls_embeddings = outputs.last_hidden_state[:, 0, :]
                all_embeddings.append(cls_embeddings.cpu())

        embeddings = torch.cat(all_embeddings, dim=0)

        if cache_name:
            torch.save(embeddings, cache_file)
            logger.info(f"Cached embeddings to {cache_file}")

        logger.info(f"BERT embeddings shape: {embeddings.shape}")
        return embeddings

    def encode_with_concat(
        self,
        texts: List[str],
        user_features: np.ndarray,
        cache_name: Optional[str] = None
    ) -> torch.Tensor:
        """
        Encode texts and concatenate with pre-computed user features.

        Args:
            texts: List of text strings
            user_features: Numpy array of user features [N, K]
            cache_name: Optional cache name

        Returns:
            Concatenated tensor [N, 768 + K]
        """
        bert_emb = self.encode(texts, cache_name=cache_name)
        user_feat = torch.FloatTensor(user_features)

        if bert_emb.shape[0] != user_feat.shape[0]:
            min_n = min(bert_emb.shape[0], user_feat.shape[0])
            logger.warning(
                f"Shape mismatch: BERT={bert_emb.shape[0]}, "
                f"UserFeatures={user_feat.shape[0]}. Truncating to {min_n}."
            )
            bert_emb = bert_emb[:min_n]
            user_feat = user_feat[:min_n]

        node_features = torch.cat([bert_emb, user_feat], dim=1)
        logger.info(f"Combined node features shape: {node_features.shape}")
        return node_features


def load_bert_encoder(
    cache_name: str = "bert_embeddings",
    cache_path: str = "./data/processed"
) -> Optional[torch.Tensor]:
    """Load cached BERT embeddings if available."""
    cache_file = Path(cache_path) / f"{cache_name}.pt"
    if cache_file.exists():
        logger.info(f"Loading cached embeddings from {cache_file}")
        return torch.load(cache_file)
    return None


if __name__ == "__main__":
    logger.info("BERTEncoder module loaded. Use BERTEncoder().encode() to encode texts.")

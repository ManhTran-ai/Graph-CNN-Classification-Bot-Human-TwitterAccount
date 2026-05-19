"""
Kaggle Dataset Downloader for Graph CNN Bot Detection.
Handles dataset download via Kaggle API with fallback error handling.
"""

import os
import sys
import logging
import zipfile
import shutil
from pathlib import Path
from typing import Optional

try:
    import kaggle
except ImportError:
    print("Kaggle package not found. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle", "-q"])
    import kaggle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


class KaggleDownloader:
    """Downloads datasets from Kaggle using the Kaggle API."""

    def __init__(self, raw_path: str = "./data/raw"):
        self.raw_path = Path(raw_path)
        self.raw_path.mkdir(parents=True, exist_ok=True)

    def setup_credentials(self, api_key_path: Optional[str] = None) -> None:
        """Ensure Kaggle credentials are available."""
        kaggle_path = Path.home() / ".kaggle" / "kaggle.json"

        if api_key_path:
            custom_path = Path(api_key_path)
            if custom_path.exists():
                kaggle_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(custom_path, kaggle_path)
                os.chmod(kaggle_path, 0o600)
                logger.info(f"Copied Kaggle credentials from {api_key_path}")
                return

        if not kaggle_path.exists():
            logger.warning(
                "Kaggle credentials not found at ~/.kaggle/kaggle.json. "
                "Please place your kaggle.json file there or provide api_key_path."
            )
        else:
            logger.info("Kaggle credentials found.")

    def download(self, dataset_slug: str, unzip: bool = True) -> Path:
        """
        Download a dataset from Kaggle.

        Args:
            dataset_slug: Kaggle dataset slug (e.g., "m迟到pkaggle/twitter-user-propaganda-detection")
            unzip: Whether to extract the zip file

        Returns:
            Path to the extracted dataset directory
        """
        logger.info(f"Starting download: kaggle datasets download -d {dataset_slug}")

        try:
            api = kaggle.KaggleApi()
            api.authenticate()
            logger.info("Kaggle API authenticated successfully.")
        except Exception as e:
            logger.error(f"Kaggle authentication failed: {e}")
            raise RuntimeError(
                "Could not authenticate with Kaggle. "
                "Ensure kaggle.json is present at ~/.kaggle/ or api_key_path."
            ) from e

        dataset_path = self.raw_path / dataset_slug.replace("/", "_")
        dataset_path.mkdir(parents=True, exist_ok=True)

        try:
            logger.info(f"Downloading dataset '{dataset_slug}'...")
            kaggle.api.dataset_download_files(
                dataset=dataset_slug,
                path=str(self.raw_path),
                unzip=unzip,
                quiet=False
            )
            logger.info("Download completed.")

            if unzip:
                zip_file = self.raw_path / f"{dataset_slug.replace('/', '_')}.zip"
                if zip_file.exists():
                    zip_file.unlink()
                    logger.info("Removed zip file after extraction.")

            return dataset_path

        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise RuntimeError(
                f"Failed to download dataset '{dataset_slug}'. "
                f"Verify the dataset slug and your API permissions."
            ) from e

    def list_files(self, dataset_path: Optional[Path] = None) -> list:
        """List files in the downloaded dataset directory."""
        if dataset_path is None:
            dataset_path = self.raw_path

        files = []
        for root, _, filenames in os.walk(dataset_path):
            for fname in filenames:
                full_path = os.path.join(root, fname)
                size_mb = os.path.getsize(full_path) / (1024 * 1024)
                files.append((full_path, size_mb))
                logger.info(f"  {full_path} ({size_mb:.2f} MB)")

        return files


def download_dataset(
    dataset_slug: str,
    raw_path: str = "./data/raw",
    api_key_path: Optional[str] = None,
    fallback_note: str = (
        "If Kaggle download fails, manually download from:\n"
        "  https://www.kaggle.com/datasets/danieltreiman/twitter-human-bots-dataset\n"
        "  and extract to ./data/raw/"
    )
) -> Path:
    """
    Convenience function to download dataset.

    Args:
        dataset_slug: Kaggle dataset slug
        raw_path: Directory to save downloaded data
        api_key_path: Optional path to kaggle.json
        fallback_note: Message to show if download fails

    Returns:
        Path to downloaded dataset
    """
    downloader = KaggleDownloader(raw_path=raw_path)
    downloader.setup_credentials(api_key_path=api_key_path)

    try:
        return downloader.download(dataset_slug)
    except Exception as e:
        logger.error(f"All download attempts failed: {e}")
        logger.info(fallback_note)
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download Kaggle dataset for Graph CNN Bot Detection")
    parser.add_argument(
        "--dataset",
        type=str,
        default="danieltreiman/twitter-human-bots-dataset",
        help="Kaggle dataset slug"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Path to kaggle.json (default: ~/.kaggle/kaggle.json)"
    )
    args = parser.parse_args()

    dataset_path = download_dataset(args.dataset, api_key_path=args.api_key)
    logger.info(f"Dataset ready at: {dataset_path}")

"""
Dataset Downloader — Downloads MovieLens 100K automatically.
Author: Jatin Thakur | Roll No: 255030001
"""

import os
import sys
import zipfile
import urllib.request

# Add parent to path so config is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def download_movielens():
    """Download and extract MovieLens 100K dataset."""
    os.makedirs(config.DATA_DIR, exist_ok=True)

    if os.path.exists(config.RATINGS_FILE):
        print(f"[✓] Dataset already exists at {config.MOVIELENS_DIR}")
        return True

    zip_path = os.path.join(config.DATA_DIR, "ml-100k.zip")

    print(f"[↓] Downloading MovieLens 100K from {config.MOVIELENS_URL} ...")
    try:
        urllib.request.urlretrieve(config.MOVIELENS_URL, zip_path)
        print(f"[✓] Downloaded to {zip_path}")
    except Exception as e:
        print(f"[✗] Download failed: {e}")
        print("    Please download manually from:")
        print(f"    {config.MOVIELENS_URL}")
        print(f"    Extract to: {config.DATA_DIR}/")
        return False

    print("[↻] Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(config.DATA_DIR)
    os.remove(zip_path)

    if os.path.exists(config.RATINGS_FILE):
        print(f"[✓] Dataset ready at {config.MOVIELENS_DIR}")
        return True
    else:
        print("[✗] Extraction failed — ratings file not found.")
        return False


if __name__ == "__main__":
    download_movielens()

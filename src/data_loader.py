"""
Data Loader — Loads and parses MovieLens 100K dataset.
Author: Jatin Thakur | Roll No: 255030001
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_ratings():
    """
    Load the MovieLens 100K ratings file.

    Returns:
        pd.DataFrame with columns: [user_id, item_id, rating, timestamp]
    """
    if not os.path.exists(config.RATINGS_FILE):
        raise FileNotFoundError(
            f"Ratings file not found at {config.RATINGS_FILE}.\n"
            "Run: python -m data.download_data"
        )

    df = pd.read_csv(
        config.RATINGS_FILE,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )
    print(f"[✓] Loaded {len(df):,} ratings from {df.user_id.nunique()} users × {df.item_id.nunique()} items")
    return df


def load_items():
    """
    Load the MovieLens 100K items (movies) file.

    Returns:
        pd.DataFrame with columns: [item_id, title, genres_str, ...]
    """
    if not os.path.exists(config.ITEMS_FILE):
        raise FileNotFoundError(f"Items file not found at {config.ITEMS_FILE}.")

    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]
    col_names = [
        "item_id", "title", "release_date", "video_release_date", "imdb_url"
    ] + genre_cols

    df = pd.read_csv(
        config.ITEMS_FILE,
        sep="|",
        names=col_names,
        encoding="latin-1",
        engine="python",
    )

    # Build a genres string column for content-based filtering
    def row_to_genres(row):
        return " ".join([g for g in genre_cols if row[g] == 1])

    df["genres_str"] = df.apply(row_to_genres, axis=1)
    print(f"[✓] Loaded {len(df):,} items (movies)")
    return df


def load_users():
    """
    Load the MovieLens 100K users file.

    Returns:
        pd.DataFrame with columns: [user_id, age, gender, occupation, zip_code]
    """
    if not os.path.exists(config.USERS_FILE):
        raise FileNotFoundError(f"Users file not found at {config.USERS_FILE}.")

    df = pd.read_csv(
        config.USERS_FILE,
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        engine="python",
    )
    print(f"[✓] Loaded {len(df):,} users")
    return df


if __name__ == "__main__":
    ratings = load_ratings()
    items = load_items()
    users = load_users()
    print("\n--- Ratings Sample ---")
    print(ratings.head())
    print(f"\nRating distribution:\n{ratings['rating'].value_counts().sort_index()}")
    print(f"\nSparsity: {1 - len(ratings) / (ratings.user_id.nunique() * ratings.item_id.nunique()):.2%}")

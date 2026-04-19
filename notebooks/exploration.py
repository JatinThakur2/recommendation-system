"""
Exploratory Data Analysis — MovieLens 100K.
Run standalone: python -m notebooks.exploration
Author: Jatin Thakur | Roll No: 255030001
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import config
from src.data_loader import load_ratings, load_items, load_users


def run_eda():
    """Run full exploratory data analysis."""
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS — MovieLens 100K")
    print("=" * 60)

    # Load data
    ratings = load_ratings()
    items = load_items()
    users = load_users()

    # Basic statistics
    print("\n--- Dataset Overview ---")
    print(f"  Total ratings:   {len(ratings):,}")
    print(f"  Unique users:    {ratings.user_id.nunique():,}")
    print(f"  Unique items:    {ratings.item_id.nunique():,}")
    print(f"  Rating range:    {ratings.rating.min()} – {ratings.rating.max()}")
    print(f"  Mean rating:     {ratings.rating.mean():.2f}")
    print(f"  Median rating:   {ratings.rating.median():.1f}")

    # Sparsity
    n_users = ratings.user_id.nunique()
    n_items = ratings.item_id.nunique()
    sparsity = 1 - len(ratings) / (n_users * n_items)
    print(f"  Sparsity:        {sparsity:.2%}")
    print(f"  Density:         {1 - sparsity:.4f}")

    # Rating distribution
    print("\n--- Rating Distribution ---")
    dist = ratings["rating"].value_counts().sort_index()
    for rating, count in dist.items():
        bar = "█" * int(count / dist.max() * 40)
        print(f"  {rating} ★: {count:>6,}  {bar}")

    # User activity
    user_activity = ratings.groupby("user_id").size()
    print("\n--- User Activity ---")
    print(f"  Mean ratings/user:   {user_activity.mean():.1f}")
    print(f"  Median ratings/user: {user_activity.median():.1f}")
    print(f"  Min ratings/user:    {user_activity.min()}")
    print(f"  Max ratings/user:    {user_activity.max()}")
    print(f"  Users with <10:      {(user_activity < 10).sum()}")
    print(f"  Users with >100:     {(user_activity > 100).sum()}")

    # Item popularity
    item_popularity = ratings.groupby("item_id").size()
    print("\n--- Item Popularity ---")
    print(f"  Mean ratings/item:   {item_popularity.mean():.1f}")
    print(f"  Median ratings/item: {item_popularity.median():.1f}")
    print(f"  Items with 1 rating: {(item_popularity == 1).sum()}")
    print(f"  Items with >100:     {(item_popularity > 100).sum()}")

    # Top 10 most rated movies
    print("\n--- Top 10 Most Rated Movies ---")
    top_items = item_popularity.nlargest(10)
    for item_id, count in top_items.items():
        title_row = items[items.item_id == item_id]
        title = title_row.iloc[0]["title"] if len(title_row) > 0 else f"Item {item_id}"
        avg_rating = ratings[ratings.item_id == item_id].rating.mean()
        print(f"  {title[:45]:<45} — {count:>4} ratings, avg {avg_rating:.2f} ★")

    # Genre distribution
    print("\n--- Genre Distribution ---")
    genre_cols = [
        "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
        "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
        "Thriller", "War", "Western",
    ]
    genre_counts = items[genre_cols].sum().sort_values(ascending=False)
    for genre, count in genre_counts.items():
        bar = "█" * int(count / genre_counts.max() * 30)
        print(f"  {genre:<14} {count:>4}  {bar}")

    # User demographics
    print("\n--- User Demographics ---")
    print(f"  Gender: {users.gender.value_counts().to_dict()}")
    print(f"  Age range: {users.age.min()} – {users.age.max()} (mean: {users.age.mean():.1f})")
    print(f"  Top occupations: {users.occupation.value_counts().head(5).to_dict()}")

    # Save plot (if matplotlib available)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("MovieLens 100K — Exploratory Data Analysis", fontsize=16, fontweight="bold")

        # Rating distribution
        dist.plot(kind="bar", ax=axes[0, 0], color="#0D7377")
        axes[0, 0].set_title("Rating Distribution")
        axes[0, 0].set_xlabel("Rating")
        axes[0, 0].set_ylabel("Count")

        # User activity histogram
        axes[0, 1].hist(user_activity, bins=50, color="#14919B", edgecolor="white")
        axes[0, 1].set_title("Ratings per User")
        axes[0, 1].set_xlabel("Number of Ratings")
        axes[0, 1].set_ylabel("Number of Users")

        # Item popularity histogram
        axes[1, 0].hist(item_popularity, bins=50, color="#45C4B0", edgecolor="white")
        axes[1, 0].set_title("Ratings per Item")
        axes[1, 0].set_xlabel("Number of Ratings")
        axes[1, 0].set_ylabel("Number of Items")

        # Genre bar chart
        genre_counts.plot(kind="barh", ax=axes[1, 1], color="#0D7377")
        axes[1, 1].set_title("Genre Distribution")
        axes[1, 1].set_xlabel("Count")

        plt.tight_layout()
        plot_path = os.path.join(config.BASE_DIR, "eda_plots.png")
        plt.savefig(plot_path, dpi=150)
        print(f"\n[✓] EDA plots saved to: {plot_path}")

    except ImportError:
        print("\n[!] matplotlib not available — skipping plots")

    print("\n[✓] EDA complete!")


if __name__ == "__main__":
    from data.download_data import download_movielens
    download_movielens()
    run_eda()

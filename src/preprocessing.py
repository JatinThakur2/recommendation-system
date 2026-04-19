"""
Data Preprocessing — Cleaning, splitting, and matrix construction.
Author: Jatin Thakur | Roll No: 255030001
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def filter_sparse_entities(df, min_user_ratings=None, min_item_ratings=None):
    """
    Remove users and items with too few ratings to ensure quality.

    Args:
        df: Ratings DataFrame
        min_user_ratings: Minimum ratings per user (default from config)
        min_item_ratings: Minimum ratings per item (default from config)

    Returns:
        Filtered DataFrame
    """
    min_user = min_user_ratings or config.MIN_USER_RATINGS
    min_item = min_item_ratings or config.MIN_ITEM_RATINGS

    before = len(df)

    # Filter users
    user_counts = df.groupby("user_id").size()
    valid_users = user_counts[user_counts >= min_user].index
    df = df[df.user_id.isin(valid_users)]

    # Filter items
    item_counts = df.groupby("item_id").size()
    valid_items = item_counts[item_counts >= min_item].index
    df = df[df.item_id.isin(valid_items)]

    after = len(df)
    print(f"[✓] Filtered: {before:,} → {after:,} ratings "
          f"({df.user_id.nunique()} users, {df.item_id.nunique()} items)")
    return df


def create_user_item_mappings(df):
    """
    Create contiguous ID mappings for users and items (0-indexed).

    Returns:
        df: DataFrame with mapped IDs
        user_map: {original_id: new_id}
        item_map: {original_id: new_id}
        reverse_user_map: {new_id: original_id}
        reverse_item_map: {new_id: original_id}
    """
    unique_users = sorted(df.user_id.unique())
    unique_items = sorted(df.item_id.unique())

    user_map = {uid: idx for idx, uid in enumerate(unique_users)}
    item_map = {iid: idx for idx, iid in enumerate(unique_items)}
    reverse_user_map = {v: k for k, v in user_map.items()}
    reverse_item_map = {v: k for k, v in item_map.items()}

    df = df.copy()
    df["user_idx"] = df["user_id"].map(user_map)
    df["item_idx"] = df["item_id"].map(item_map)

    print(f"[✓] Created mappings: {len(user_map)} users, {len(item_map)} items (0-indexed)")
    return df, user_map, item_map, reverse_user_map, reverse_item_map


def split_data(df, test_size=None, random_state=None):
    """
    Split into train and test sets, stratified by user.

    Returns:
        train_df, test_df
    """
    ts = test_size or config.TEST_SIZE
    rs = random_state or config.RANDOM_STATE

    train_df, test_df = train_test_split(
        df, test_size=ts, random_state=rs, stratify=df["user_idx"]
    )
    print(f"[✓] Split: {len(train_df):,} train / {len(test_df):,} test ({ts:.0%} test)")
    return train_df, test_df


def build_rating_matrix(df, n_users, n_items):
    """
    Build a sparse user-item rating matrix.

    Returns:
        scipy.sparse.csr_matrix of shape (n_users, n_items)
    """
    matrix = csr_matrix(
        (df["rating"].values, (df["user_idx"].values, df["item_idx"].values)),
        shape=(n_users, n_items),
    )
    density = matrix.nnz / (n_users * n_items)
    print(f"[✓] Rating matrix: {n_users}×{n_items}, density={density:.4f}, sparsity={1 - density:.2%}")
    return matrix


def normalize_ratings(matrix):
    """
    Mean-center ratings per user (subtract user mean from each rating).

    Returns:
        normalized_matrix (dense), user_means
    """
    dense = matrix.toarray().astype(float)
    # Replace 0s with NaN for mean calculation
    dense[dense == 0] = np.nan
    user_means = np.nanmean(dense, axis=1)
    # Replace NaN back to 0 after subtracting mean
    for i in range(dense.shape[0]):
        mask = ~np.isnan(dense[i])
        dense[i, mask] -= user_means[i]
    dense = np.nan_to_num(dense, nan=0.0)
    print(f"[✓] Normalized ratings (mean-centered per user)")
    return dense, user_means


def preprocess_pipeline(ratings_df):
    """
    Full preprocessing pipeline.

    Args:
        ratings_df: Raw ratings DataFrame

    Returns:
        dict with all processed data
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    # Step 1: Filter
    df = filter_sparse_entities(ratings_df)

    # Step 2: Create mappings
    df, user_map, item_map, rev_user, rev_item = create_user_item_mappings(df)
    n_users = len(user_map)
    n_items = len(item_map)

    # Step 3: Split
    train_df, test_df = split_data(df)

    # Step 4: Build matrix
    train_matrix = build_rating_matrix(train_df, n_users, n_items)

    # Step 5: Normalize
    norm_matrix, user_means = normalize_ratings(train_matrix)

    return {
        "df": df,
        "train_df": train_df,
        "test_df": test_df,
        "train_matrix": train_matrix,
        "norm_matrix": norm_matrix,
        "user_means": user_means,
        "n_users": n_users,
        "n_items": n_items,
        "user_map": user_map,
        "item_map": item_map,
        "reverse_user_map": rev_user,
        "reverse_item_map": rev_item,
    }

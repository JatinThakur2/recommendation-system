"""
User-Based Collaborative Filtering
Finds similar users via cosine similarity, predicts from neighbors' ratings.
Author: Jatin Thakur | Roll No: 255030001

Reference:
    B. Sarwar et al., "Item-based collaborative filtering recommendation
    algorithms," Proc. 10th Int. Conf. WWW, 2001.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class UserBasedCF:
    """
    User-Based Collaborative Filtering recommender.

    How it works:
        1. Compute cosine similarity between all user pairs
        2. For a target (user, item), find top-k similar users who rated that item
        3. Predict rating as weighted average of neighbors' ratings
    """

    def __init__(self, k=30):
        """
        Args:
            k: Number of nearest neighbors to consider
        """
        self.k = k
        self.user_similarity = None
        self.matrix = None
        self.is_fitted = False

    def fit(self, train_matrix):
        """
        Compute user-user similarity matrix.

        Args:
            train_matrix: scipy.sparse or numpy array (n_users × n_items)
        """
        print(f"  [User-CF] Computing user-user similarity (k={self.k})...")
        if hasattr(train_matrix, "toarray"):
            self.matrix = train_matrix.toarray()
        else:
            self.matrix = np.array(train_matrix)

        self.user_similarity = cosine_similarity(self.matrix)
        # Zero out self-similarity
        np.fill_diagonal(self.user_similarity, 0)
        self.is_fitted = True
        print(f"  [User-CF] ✓ Fitted — similarity matrix shape: {self.user_similarity.shape}")

    def predict(self, user_idx, item_idx):
        """
        Predict a single user-item rating.

        Args:
            user_idx: User index (0-based)
            item_idx: Item index (0-based)

        Returns:
            Predicted rating (float)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        sim_scores = self.user_similarity[user_idx]
        item_ratings = self.matrix[:, item_idx]

        # Only consider users who actually rated this item
        rated_mask = item_ratings > 0
        if not np.any(rated_mask):
            return 3.0  # Default rating when no data available

        sim_rated = sim_scores[rated_mask]
        ratings_rated = item_ratings[rated_mask]

        # Get top-k most similar users
        if len(sim_rated) > self.k:
            top_k_idx = np.argsort(sim_rated)[-self.k:]
        else:
            top_k_idx = np.arange(len(sim_rated))

        numerator = np.dot(sim_rated[top_k_idx], ratings_rated[top_k_idx])
        denominator = np.sum(np.abs(sim_rated[top_k_idx])) + 1e-8

        pred = numerator / denominator
        return np.clip(pred, 1.0, 5.0)

    def predict_batch(self, user_item_pairs):
        """
        Predict ratings for multiple (user, item) pairs.

        Args:
            user_item_pairs: list of (user_idx, item_idx) tuples

        Returns:
            numpy array of predictions
        """
        return np.array([self.predict(u, i) for u, i in user_item_pairs])

    def recommend(self, user_idx, n=10, exclude_rated=True):
        """
        Get top-N item recommendations for a user.

        Args:
            user_idx: User index
            n: Number of recommendations
            exclude_rated: Whether to exclude items already rated

        Returns:
            List of (item_idx, predicted_rating) tuples
        """
        n_items = self.matrix.shape[1]
        scores = []

        for item_idx in range(n_items):
            if exclude_rated and self.matrix[user_idx, item_idx] > 0:
                continue
            pred = self.predict(user_idx, item_idx)
            scores.append((item_idx, pred))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:n]

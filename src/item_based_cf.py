"""
Item-Based Collaborative Filtering
Computes similarity between items based on co-rating patterns.
Author: Jatin Thakur | Roll No: 255030001

Reference:
    G. Linden, B. Smith, and J. York, "Amazon.com Recommendations:
    Item-to-Item Collaborative Filtering," IEEE Internet Comput., 2003.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class ItemBasedCF:
    """
    Item-Based Collaborative Filtering recommender.

    How it works:
        1. Compute cosine similarity between all item pairs
        2. For a target (user, item), find top-k similar items the user has rated
        3. Predict rating as weighted average of those ratings
    """

    def __init__(self, k=30):
        self.k = k
        self.item_similarity = None
        self.matrix = None
        self.is_fitted = False

    def fit(self, train_matrix):
        """
        Compute item-item similarity matrix.

        Args:
            train_matrix: scipy.sparse or numpy array (n_users × n_items)
        """
        print(f"  [Item-CF] Computing item-item similarity (k={self.k})...")
        if hasattr(train_matrix, "toarray"):
            self.matrix = train_matrix.toarray()
        else:
            self.matrix = np.array(train_matrix)

        # Transpose: items as rows for similarity
        self.item_similarity = cosine_similarity(self.matrix.T)
        np.fill_diagonal(self.item_similarity, 0)
        self.is_fitted = True
        print(f"  [Item-CF] ✓ Fitted — similarity matrix shape: {self.item_similarity.shape}")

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

        sim_scores = self.item_similarity[item_idx]
        user_ratings = self.matrix[user_idx]

        # Only consider items the user has rated
        rated_mask = user_ratings > 0
        if not np.any(rated_mask):
            return 3.0

        sim_to_rated = sim_scores[rated_mask]
        actual_ratings = user_ratings[rated_mask]

        # Get top-k most similar items
        if len(sim_to_rated) > self.k:
            top_k_idx = np.argsort(sim_to_rated)[-self.k:]
        else:
            top_k_idx = np.arange(len(sim_to_rated))

        numerator = np.dot(sim_to_rated[top_k_idx], actual_ratings[top_k_idx])
        denominator = np.sum(np.abs(sim_to_rated[top_k_idx])) + 1e-8

        pred = numerator / denominator
        return np.clip(pred, 1.0, 5.0)

    def predict_batch(self, user_item_pairs):
        """Predict ratings for multiple (user, item) pairs."""
        return np.array([self.predict(u, i) for u, i in user_item_pairs])

    def recommend(self, user_idx, n=10, exclude_rated=True):
        """
        Get top-N item recommendations for a user.

        Args:
            user_idx: User index
            n: Number of recommendations
            exclude_rated: Whether to exclude already-rated items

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

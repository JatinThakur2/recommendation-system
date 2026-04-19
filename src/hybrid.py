"""
Hybrid Recommendation System — Combines CF and Content-Based approaches.
Uses weighted combination with cold-start switching.
Author: Jatin Thakur | Roll No: 255030001

Reference:
    R. Burke, "Hybrid Recommender Systems: Survey and Experiments,"
    User Model. User-Adapt. Interact., vol. 12, no. 4, 2002.
"""

import numpy as np


class HybridRecommender:
    """
    Hybrid Recommender combining Collaborative Filtering and Content-Based.

    Strategy:
        - For users with enough ratings (>= min_ratings): weighted combination
        - For cold-start users: fallback to content-based only
    """

    def __init__(self, cf_model, cb_model, cf_weight=0.6, cb_weight=0.4, min_ratings=5):
        """
        Args:
            cf_model: A fitted collaborative filtering model (must have .predict())
            cb_model: A fitted content-based model (must have .predict())
            cf_weight: Weight for CF predictions (0-1)
            cb_weight: Weight for CB predictions (0-1)
            min_ratings: Minimum ratings for a user to use CF
        """
        self.cf_model = cf_model
        self.cb_model = cb_model
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.min_ratings = min_ratings
        self.matrix = None
        self.is_fitted = False

    def fit(self, train_matrix):
        """
        Store the training matrix for cold-start detection.

        Note: The individual models (cf_model, cb_model) should already be fitted.
        """
        print(f"  [Hybrid] Combining CF (w={self.cf_weight}) + CB (w={self.cb_weight}), "
              f"cold-start threshold={self.min_ratings}")

        if hasattr(train_matrix, "toarray"):
            self.matrix = train_matrix.toarray()
        else:
            self.matrix = np.array(train_matrix)

        self.is_fitted = True
        print(f"  [Hybrid] ✓ Fitted")

    def predict(self, user_idx, item_idx):
        """
        Predict using hybrid strategy.

        Cold-start users → content-based only.
        Others → weighted combination of CF and CB.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")

        # Count how many items this user has rated
        user_n_ratings = np.count_nonzero(self.matrix[user_idx])

        # Cold-start: use content-based only
        if user_n_ratings < self.min_ratings:
            return self.cb_model.predict(user_idx, item_idx)

        # Weighted combination
        cf_pred = self.cf_model.predict(user_idx, item_idx)
        cb_pred = self.cb_model.predict(user_idx, item_idx)
        hybrid_pred = self.cf_weight * cf_pred + self.cb_weight * cb_pred

        return np.clip(hybrid_pred, 1.0, 5.0)

    def predict_batch(self, user_item_pairs):
        """Predict ratings for multiple (user, item) pairs."""
        return np.array([self.predict(u, i) for u, i in user_item_pairs])

    def recommend(self, user_idx, n=10, exclude_rated=True):
        """Get top-N recommendations for a user."""
        n_items = self.matrix.shape[1]
        scores = []

        for item_idx in range(n_items):
            if exclude_rated and self.matrix[user_idx, item_idx] > 0:
                continue
            pred = self.predict(user_idx, item_idx)
            scores.append((item_idx, pred))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:n]

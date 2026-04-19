"""
Content-Based Filtering using TF-IDF on movie genres.
Recommends items similar to those the user has liked based on item features.
Author: Jatin Thakur | Roll No: 255030001

Reference:
    M. J. Pazzani and D. Billsus, "Content-Based Recommendation Systems,"
    The Adaptive Web, Springer, 2007.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """
    Content-Based recommender using TF-IDF on item genre descriptions.

    How it works:
        1. Convert item genres into TF-IDF vectors
        2. Compute item-item similarity using cosine similarity
        3. For a user, find items similar to their highly rated items
    """

    def __init__(self, max_features=5000):
        self.max_features = max_features
        self.tfidf = None
        self.tfidf_matrix = None
        self.content_sim = None
        self.matrix = None
        self.is_fitted = False

    def fit(self, train_matrix, items_df, item_map):
        """
        Build TF-IDF item profiles and compute content similarity.

        Args:
            train_matrix: Rating matrix (n_users × n_items)
            items_df: DataFrame with 'item_id' and 'genres_str' columns
            item_map: {original_item_id: mapped_index}
        """
        print(f"  [Content] Building TF-IDF profiles (max_features={self.max_features})...")

        if hasattr(train_matrix, "toarray"):
            self.matrix = train_matrix.toarray()
        else:
            self.matrix = np.array(train_matrix)

        n_items = self.matrix.shape[1]

        # Build genre text for each mapped item index
        genre_texts = []
        reverse_item_map = {v: k for k, v in item_map.items()}

        for idx in range(n_items):
            original_id = reverse_item_map.get(idx)
            row = items_df[items_df.item_id == original_id]
            if len(row) > 0 and pd.notna(row.iloc[0]["genres_str"]):
                genre_texts.append(row.iloc[0]["genres_str"])
            else:
                genre_texts.append("")

        # TF-IDF vectorization
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=self.max_features)
        self.tfidf_matrix = self.tfidf.fit_transform(genre_texts)

        # Item-item content similarity
        self.content_sim = cosine_similarity(self.tfidf_matrix)
        np.fill_diagonal(self.content_sim, 0)

        self.is_fitted = True
        print(f"  [Content] ✓ Fitted — TF-IDF shape: {self.tfidf_matrix.shape}, "
              f"vocab size: {len(self.tfidf.vocabulary_)}")

    def predict(self, user_idx, item_idx):
        """
        Predict a user-item rating based on content similarity to rated items.

        Uses weighted average of content similarities to items the user rated highly.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        user_ratings = self.matrix[user_idx]
        rated_mask = user_ratings > 0

        if not np.any(rated_mask):
            return 3.0

        # Content similarity between target item and all rated items
        sim_to_rated = self.content_sim[item_idx][rated_mask]
        ratings_of_rated = user_ratings[rated_mask]

        # Take top similar rated items
        k = min(20, len(sim_to_rated))
        if k == 0:
            return 3.0

        top_k = np.argsort(sim_to_rated)[-k:]
        numerator = np.dot(sim_to_rated[top_k], ratings_of_rated[top_k])
        denominator = np.sum(np.abs(sim_to_rated[top_k])) + 1e-8

        pred = numerator / denominator
        return np.clip(pred, 1.0, 5.0)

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

    def recommend_similar_items(self, item_idx, n=10):
        """
        Find items most similar to a given item by content.

        Args:
            item_idx: Source item index
            n: Number of similar items

        Returns:
            List of (item_idx, similarity_score) tuples
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")

        sims = self.content_sim[item_idx]
        top_indices = np.argsort(sims)[::-1][:n]
        return [(idx, sims[idx]) for idx in top_indices]


# Need pandas for fit()
import pandas as pd

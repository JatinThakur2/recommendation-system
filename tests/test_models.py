"""
Unit Tests for Recommendation System Models.
Run: python -m pytest tests/ -v
Author: Jatin Thakur | Roll No: 255030001
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.user_based_cf import UserBasedCF
from src.item_based_cf import ItemBasedCF
from src.evaluation import rmse, mae, precision_at_k, recall_at_k, ndcg_at_k


# ============================================================
# TEST FIXTURES
# ============================================================
def make_toy_matrix():
    """Create a small toy rating matrix for testing."""
    # 5 users × 6 items
    data = np.array([
        [5, 3, 0, 1, 4, 0],
        [4, 0, 0, 1, 0, 2],
        [1, 1, 0, 5, 0, 4],
        [0, 0, 5, 4, 0, 3],
        [0, 3, 4, 0, 3, 0],
    ], dtype=float)
    return csr_matrix(data)


def make_toy_df():
    """Create a small toy DataFrame for testing."""
    rows = []
    matrix = make_toy_matrix().toarray()
    for u in range(matrix.shape[0]):
        for i in range(matrix.shape[1]):
            if matrix[u, i] > 0:
                rows.append({"user_idx": u, "item_idx": i, "rating": matrix[u, i]})
    return pd.DataFrame(rows)


# ============================================================
# MODEL TESTS
# ============================================================
class TestUserBasedCF:
    """Tests for User-Based Collaborative Filtering."""

    def test_fit(self):
        matrix = make_toy_matrix()
        model = UserBasedCF(k=3)
        model.fit(matrix)
        assert model.is_fitted
        assert model.user_similarity.shape == (5, 5)

    def test_predict_returns_valid_range(self):
        matrix = make_toy_matrix()
        model = UserBasedCF(k=3)
        model.fit(matrix)
        pred = model.predict(0, 2)  # User 0, Item 2 (unrated)
        assert 1.0 <= pred <= 5.0

    def test_recommend_returns_correct_count(self):
        matrix = make_toy_matrix()
        model = UserBasedCF(k=3)
        model.fit(matrix)
        recs = model.recommend(0, n=3)
        assert len(recs) <= 3
        assert all(isinstance(r, tuple) and len(r) == 2 for r in recs)

    def test_recommend_excludes_rated(self):
        matrix = make_toy_matrix()
        model = UserBasedCF(k=3)
        model.fit(matrix)
        dense = matrix.toarray()
        recs = model.recommend(0, n=5, exclude_rated=True)
        rated_items = set(np.where(dense[0] > 0)[0])
        rec_items = {r[0] for r in recs}
        assert len(rec_items & rated_items) == 0

    def test_predict_batch(self):
        matrix = make_toy_matrix()
        model = UserBasedCF(k=3)
        model.fit(matrix)
        pairs = [(0, 2), (1, 4), (2, 1)]
        preds = model.predict_batch(pairs)
        assert len(preds) == 3
        assert all(1.0 <= p <= 5.0 for p in preds)


class TestItemBasedCF:
    """Tests for Item-Based Collaborative Filtering."""

    def test_fit(self):
        matrix = make_toy_matrix()
        model = ItemBasedCF(k=3)
        model.fit(matrix)
        assert model.is_fitted
        assert model.item_similarity.shape == (6, 6)

    def test_predict_returns_valid_range(self):
        matrix = make_toy_matrix()
        model = ItemBasedCF(k=3)
        model.fit(matrix)
        pred = model.predict(0, 2)
        assert 1.0 <= pred <= 5.0

    def test_recommend(self):
        matrix = make_toy_matrix()
        model = ItemBasedCF(k=3)
        model.fit(matrix)
        recs = model.recommend(0, n=2)
        assert len(recs) <= 2


# ============================================================
# METRIC TESTS
# ============================================================
class TestMetrics:
    """Tests for evaluation metrics."""

    def test_rmse(self):
        y_true = np.array([3.0, 4.0, 5.0])
        y_pred = np.array([3.0, 4.0, 5.0])
        assert rmse(y_true, y_pred) == 0.0

    def test_rmse_nonzero(self):
        y_true = np.array([3.0, 4.0, 5.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        assert abs(rmse(y_true, y_pred) - 1.0) < 1e-6

    def test_mae(self):
        y_true = np.array([3.0, 4.0, 5.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        assert abs(mae(y_true, y_pred) - 1.0) < 1e-6

    def test_precision_at_k(self):
        recommended = [1, 2, 3, 4, 5]
        relevant = {2, 4, 6}
        p = precision_at_k(recommended, relevant, k=5)
        assert abs(p - 0.4) < 1e-6

    def test_recall_at_k(self):
        recommended = [1, 2, 3, 4, 5]
        relevant = {2, 4, 6}
        r = recall_at_k(recommended, relevant, k=5)
        assert abs(r - 2.0 / 3.0) < 1e-6

    def test_ndcg_at_k_perfect(self):
        recommended = [1, 2, 3]
        relevant = {1, 2, 3}
        n = ndcg_at_k(recommended, relevant, k=3)
        assert abs(n - 1.0) < 1e-6

    def test_ndcg_at_k_empty(self):
        recommended = [1, 2, 3]
        relevant = set()
        n = ndcg_at_k(recommended, relevant, k=3)
        assert n == 0.0

    def test_precision_empty_recommendations(self):
        p = precision_at_k([], {1, 2}, k=5)
        assert p == 0.0

    def test_recall_empty_relevant(self):
        r = recall_at_k([1, 2, 3], set(), k=3)
        assert r == 0.0


# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    print("Running tests...")
    print("\n--- UserBasedCF ---")
    t = TestUserBasedCF()
    t.test_fit(); print("  ✓ test_fit")
    t.test_predict_returns_valid_range(); print("  ✓ test_predict_returns_valid_range")
    t.test_recommend_returns_correct_count(); print("  ✓ test_recommend_returns_correct_count")
    t.test_recommend_excludes_rated(); print("  ✓ test_recommend_excludes_rated")
    t.test_predict_batch(); print("  ✓ test_predict_batch")

    print("\n--- ItemBasedCF ---")
    t2 = TestItemBasedCF()
    t2.test_fit(); print("  ✓ test_fit")
    t2.test_predict_returns_valid_range(); print("  ✓ test_predict_returns_valid_range")
    t2.test_recommend(); print("  ✓ test_recommend")

    print("\n--- Metrics ---")
    t3 = TestMetrics()
    t3.test_rmse(); print("  ✓ test_rmse")
    t3.test_rmse_nonzero(); print("  ✓ test_rmse_nonzero")
    t3.test_mae(); print("  ✓ test_mae")
    t3.test_precision_at_k(); print("  ✓ test_precision_at_k")
    t3.test_recall_at_k(); print("  ✓ test_recall_at_k")
    t3.test_ndcg_at_k_perfect(); print("  ✓ test_ndcg_at_k_perfect")
    t3.test_ndcg_at_k_empty(); print("  ✓ test_ndcg_at_k_empty")
    t3.test_precision_empty_recommendations(); print("  ✓ test_precision_empty_recommendations")
    t3.test_recall_empty_relevant(); print("  ✓ test_recall_empty_relevant")

    print("\n✅ All tests passed!")

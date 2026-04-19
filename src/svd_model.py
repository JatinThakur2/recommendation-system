"""
SVD Matrix Factorization using the Surprise library.
Decomposes user-item matrix into latent factor spaces.
Author: Jatin Thakur | Roll No: 255030001

Reference:
    Y. Koren, R. Bell, and C. Volinsky, "Matrix Factorization Techniques
    for Recommender Systems," Computer, vol. 42, no. 8, 2009.
"""

import numpy as np
import pandas as pd

try:
    from surprise import SVD, Dataset, Reader, accuracy
    from surprise.model_selection import cross_validate
    _SURPRISE_IMPORT_ERROR = None
except ModuleNotFoundError as e:
    SVD = Dataset = Reader = accuracy = cross_validate = None
    _SURPRISE_IMPORT_ERROR = e


class SVDRecommender:
    """
    SVD-based recommender using the Surprise library.

    How it works:
        1. Load data into Surprise format
        2. Train SVD model (gradient descent on latent factors)
        3. Predict ratings for any user-item pair
    """

    def __init__(self, n_factors=100, n_epochs=30, lr=0.005, reg=0.02):
        if _SURPRISE_IMPORT_ERROR is not None:
            raise ImportError(
                "SVDRecommender requires optional dependency 'scikit-surprise'. "
                "Install it with: pip install scikit-surprise"
            ) from _SURPRISE_IMPORT_ERROR

        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.model = None
        self.trainset = None
        self.is_fitted = False

    def fit(self, train_df):
        """
        Train the SVD model.

        Args:
            train_df: DataFrame with columns [user_idx, item_idx, rating]
        """
        print(f"  [SVD] Training (factors={self.n_factors}, epochs={self.n_epochs}, "
              f"lr={self.lr}, reg={self.reg})...")

        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_df[["user_idx", "item_idx", "rating"]].copy(), reader
        )

        self.trainset = data.build_full_trainset()
        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr,
            reg_all=self.reg,
            verbose=False,
        )
        self.model.fit(self.trainset)
        self.is_fitted = True
        print(f"  [SVD] ✓ Fitted — {self.n_factors} latent factors")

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

        pred = self.model.predict(uid=user_idx, iid=item_idx)
        return pred.est

    def predict_batch(self, user_item_pairs):
        """Predict ratings for multiple (user, item) pairs."""
        return np.array([self.predict(u, i) for u, i in user_item_pairs])

    def recommend(self, user_idx, n_items_total=None, n=10, rated_items=None):
        """
        Get top-N recommendations for a user.

        Args:
            user_idx: User index
            n_items_total: Total number of items in the system
            n: Number of recommendations
            rated_items: Set of item indices already rated by user (to exclude)

        Returns:
            List of (item_idx, predicted_rating) tuples
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")

        if n_items_total is None:
            n_items_total = self.trainset.n_items

        rated = rated_items or set()
        scores = []

        for item_idx in range(n_items_total):
            if item_idx in rated:
                continue
            pred = self.predict(user_idx, item_idx)
            scores.append((item_idx, pred))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:n]

    def cross_validate_model(self, train_df, cv=5):
        """
        Run cross-validation and print results.

        Args:
            train_df: Training DataFrame
            cv: Number of folds

        Returns:
            dict with RMSE and MAE scores
        """
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_df[["user_idx", "item_idx", "rating"]].copy(), reader
        )
        algo = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr,
            reg_all=self.reg,
            verbose=False,
        )
        results = cross_validate(algo, data, measures=["RMSE", "MAE"], cv=cv, verbose=False)
        print(f"  [SVD] Cross-validation ({cv}-fold):")
        print(f"    RMSE: {results['test_rmse'].mean():.4f} ± {results['test_rmse'].std():.4f}")
        print(f"    MAE:  {results['test_mae'].mean():.4f} ± {results['test_mae'].std():.4f}")
        return results

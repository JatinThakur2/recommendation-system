"""
Evaluation Metrics for Recommendation Systems.
RMSE, MAE, Precision@K, Recall@K, NDCG@K.
Author: Jatin Thakur | Roll No: 255030001

Reference:
    K. Järvelin and J. Kekäläinen, "Cumulated Gain-Based Evaluation of
    IR Techniques," ACM Trans. Inf. Syst., vol. 20, no. 4, 2002.
"""

import time
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def rmse(y_true, y_pred):
    """Root Mean Square Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true, y_pred):
    """Mean Absolute Error."""
    return mean_absolute_error(y_true, y_pred)


def precision_at_k(recommended, relevant, k=10):
    """
    Precision@K — fraction of top-K recommendations that are relevant.

    Args:
        recommended: List of recommended item indices (ranked)
        relevant: Set of relevant item indices
        k: Cutoff
    """
    rec_k = recommended[:k]
    if len(rec_k) == 0:
        return 0.0
    return len(set(rec_k) & set(relevant)) / k


def recall_at_k(recommended, relevant, k=10):
    """
    Recall@K — fraction of relevant items found in top-K.

    Args:
        recommended: List of recommended item indices (ranked)
        relevant: Set of relevant item indices
        k: Cutoff
    """
    if len(relevant) == 0:
        return 0.0
    rec_k = recommended[:k]
    return len(set(rec_k) & set(relevant)) / len(relevant)


def ndcg_at_k(recommended, relevant, k=10):
    """
    Normalized Discounted Cumulative Gain @ K.

    Args:
        recommended: List of recommended item indices (ranked)
        relevant: Set of relevant item indices
        k: Cutoff
    """
    rec_k = recommended[:k]

    # DCG
    dcg = 0.0
    for i, item in enumerate(rec_k):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)  # i+2 because position is 1-indexed

    # Ideal DCG
    n_relevant = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_relevant))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def evaluate_rating_predictions(model, test_df, sample_size=None):
    """
    Evaluate a model on rating prediction accuracy (RMSE, MAE).

    Args:
        model: Fitted model with predict(user_idx, item_idx) method
        test_df: DataFrame with [user_idx, item_idx, rating]
        sample_size: If set, evaluate on a random sample for speed

    Returns:
        dict with 'rmse', 'mae', 'time'
    """
    df = test_df
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    pairs = list(zip(df["user_idx"].values, df["item_idx"].values))
    y_true = df["rating"].values

    start = time.time()
    if hasattr(model, "predict_batch"):
        y_pred = model.predict_batch(pairs)
    else:
        y_pred = np.array([model.predict(u, i) for u, i in pairs])
    elapsed = time.time() - start

    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "time": elapsed,
        "n_predictions": len(pairs),
    }


def evaluate_ranking(model, test_df, train_matrix, n_users_sample=100,
                     k=10, threshold=3.5):
    """
    Evaluate a model on ranking quality (Precision@K, Recall@K, NDCG@K).

    Args:
        model: Fitted model with recommend() method
        test_df: Test DataFrame with [user_idx, item_idx, rating]
        train_matrix: Training matrix (to know rated items)
        n_users_sample: Number of users to sample for evaluation
        k: Top-K cutoff
        threshold: Rating threshold for "relevant" items

    Returns:
        dict with 'precision@k', 'recall@k', 'ndcg@k'
    """
    if hasattr(train_matrix, "toarray"):
        train_dense = train_matrix.toarray()
    else:
        train_dense = np.array(train_matrix)

    # Get unique test users
    test_users = test_df["user_idx"].unique()
    if len(test_users) > n_users_sample:
        rng = np.random.RandomState(42)
        test_users = rng.choice(test_users, size=n_users_sample, replace=False)

    precisions, recalls, ndcgs = [], [], []

    for user_idx in test_users:
        # Ground truth: items the user rated >= threshold in test set
        user_test = test_df[
            (test_df.user_idx == user_idx) & (test_df.rating >= threshold)
        ]
        relevant = set(user_test.item_idx.values)

        if len(relevant) == 0:
            continue

        # Get recommendations
        rated_items = set(np.where(train_dense[user_idx] > 0)[0])
        try:
            if hasattr(model, "recommend"):
                recs = model.recommend(user_idx, n=k)
                if isinstance(recs, list) and len(recs) > 0:
                    if isinstance(recs[0], tuple):
                        rec_items = [r[0] for r in recs]
                    else:
                        rec_items = recs
                else:
                    continue
            else:
                continue
        except Exception:
            continue

        precisions.append(precision_at_k(rec_items, relevant, k))
        recalls.append(recall_at_k(rec_items, relevant, k))
        ndcgs.append(ndcg_at_k(rec_items, relevant, k))

    return {
        f"precision@{k}": np.mean(precisions) if precisions else 0.0,
        f"recall@{k}": np.mean(recalls) if recalls else 0.0,
        f"ndcg@{k}": np.mean(ndcgs) if ndcgs else 0.0,
        "n_users_evaluated": len(precisions),
    }


def full_evaluation(model, test_df, train_matrix, model_name="Model",
                    sample_size=5000, k=10):
    """
    Run complete evaluation (rating + ranking metrics).

    Returns:
        dict with all metrics
    """
    print(f"\n  Evaluating [{model_name}]...")

    # Rating accuracy
    rating_metrics = evaluate_rating_predictions(model, test_df, sample_size)
    print(f"    RMSE: {rating_metrics['rmse']:.4f} | MAE: {rating_metrics['mae']:.4f} "
          f"| Time: {rating_metrics['time']:.2f}s")

    # Ranking quality
    ranking_metrics = evaluate_ranking(model, test_df, train_matrix, k=k)
    print(f"    P@{k}: {ranking_metrics[f'precision@{k}']:.4f} | "
          f"R@{k}: {ranking_metrics[f'recall@{k}']:.4f} | "
          f"NDCG@{k}: {ranking_metrics[f'ndcg@{k}']:.4f}")

    return {**rating_metrics, **ranking_metrics, "model": model_name}

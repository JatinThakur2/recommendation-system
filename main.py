"""
╔══════════════════════════════════════════════════════════════╗
║   RECOMMENDATION SYSTEM — Complete Pipeline                  ║
║   Author: Jatin Thakur | Roll No: 255030001                 ║
║                                                              ║
║   Run: python main.py                                        ║
║                                                              ║
║   This script runs the full pipeline:                        ║
║     1. Download dataset                                      ║
║     2. Preprocess data                                       ║
║     3. Train all 6 models                                    ║
║     4. Evaluate and compare                                  ║
║     5. Save models for API serving                           ║
║     6. Show sample recommendations                           ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import sys
import time
import pickle
import numpy as np
import pandas as pd

import config
from data.download_data import download_movielens
from src.data_loader import load_ratings, load_items, load_users
from src.preprocessing import preprocess_pipeline
from src.user_based_cf import UserBasedCF
from src.item_based_cf import ItemBasedCF
from src.content_based import ContentBasedRecommender
from src.neural_cf import NeuralCFRecommender
from src.hybrid import HybridRecommender
from src.evaluation import full_evaluation

try:
    from src.svd_model import SVDRecommender
except Exception:
    SVDRecommender = None


def print_banner():
    print()
    print("╔" + "═" * 62 + "╗")
    print("║  🎬 RECOMMENDATION SYSTEM — Build from Scratch               ║")
    print("║  Author: Jatin Thakur | Roll No: 255030001                   ║")
    print("╚" + "═" * 62 + "╝")
    print()


def save_model(model, name):
    """Save a trained model to disk."""
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    path = os.path.join(config.MODEL_DIR, f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  [💾] Saved {name} → {path}")


def save_data_context(data, items_df):
    """Save data context (mappings, titles) for API use."""
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    # Build item title lookup
    item_titles = {}
    for _, row in items_df.iterrows():
        item_titles[row["item_id"]] = row["title"]

    context = {
        "user_map": data["user_map"],
        "item_map": data["item_map"],
        "reverse_user_map": data["reverse_user_map"],
        "reverse_item_map": data["reverse_item_map"],
        "n_users": data["n_users"],
        "n_items": data["n_items"],
        "item_titles": item_titles,
    }

    path = os.path.join(config.MODEL_DIR, "data_context.pkl")
    with open(path, "wb") as f:
        pickle.dump(context, f)
    print(f"  [💾] Saved data context → {path}")


def print_comparison_table(results):
    """Print a formatted comparison table."""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON RESULTS")
    print("=" * 80)
    print(f"{'Model':<20} {'RMSE':>8} {'MAE':>8} {'P@10':>8} {'R@10':>8} {'NDCG@10':>8} {'Time':>8}")
    print("-" * 80)

    for r in results:
        print(f"{r['model']:<20} "
              f"{r['rmse']:>8.4f} "
              f"{r['mae']:>8.4f} "
              f"{r.get('precision@10', 0):>8.4f} "
              f"{r.get('recall@10', 0):>8.4f} "
              f"{r.get('ndcg@10', 0):>8.4f} "
              f"{r['time']:>7.1f}s")

    # Find best model
    best = min(results, key=lambda x: x["rmse"])
    print("-" * 80)
    print(f"🏆 Best RMSE: {best['model']} ({best['rmse']:.4f})")
    print()


def show_sample_recommendations(model, data, items_df, model_name, user_idx=0, n=10):
    """Display sample recommendations for a user."""
    reverse_item = data["reverse_item_map"]
    reverse_user = data["reverse_user_map"]
    original_user_id = reverse_user.get(user_idx, user_idx)

    print(f"\n--- Sample Recommendations for User {original_user_id} [{model_name}] ---")

    recs = model.recommend(user_idx, n=n)

    for rank, (item_idx, score) in enumerate(recs, 1):
        original_item_id = reverse_item.get(item_idx, item_idx)
        title_row = items_df[items_df.item_id == original_item_id]
        title = title_row.iloc[0]["title"] if len(title_row) > 0 else f"Item {original_item_id}"
        print(f"  {rank:>2}. {title[:50]:<50} (predicted: {score:.2f} ★)")


def main():
    """Run the complete recommendation system pipeline."""
    total_start = time.time()
    print_banner()

    # ========================================================
    # STEP 1: Download Dataset
    # ========================================================
    print("=" * 60)
    print("STEP 1: Download Dataset")
    print("=" * 60)
    if not download_movielens():
        print("Failed to download dataset. Exiting.")
        sys.exit(1)

    # ========================================================
    # STEP 2: Load & Preprocess Data
    # ========================================================
    ratings_df = load_ratings()
    items_df = load_items()
    users_df = load_users()

    data = preprocess_pipeline(ratings_df)

    # Save context for API
    save_data_context(data, items_df)

    # ========================================================
    # STEP 3: Train All Models
    # ========================================================
    print("\n" + "=" * 60)
    print("STEP 3: Train All Models")
    print("=" * 60)

    models = {}

    # 3a. User-Based CF
    print("\n[1/6] User-Based Collaborative Filtering")
    user_cf = UserBasedCF(k=config.CF_K_NEIGHBORS)
    user_cf.fit(data["train_matrix"])
    models["user_cf"] = user_cf
    save_model(user_cf, "user_cf")

    # 3b. Item-Based CF
    print("\n[2/6] Item-Based Collaborative Filtering")
    item_cf = ItemBasedCF(k=config.CF_K_NEIGHBORS)
    item_cf.fit(data["train_matrix"])
    models["item_cf"] = item_cf
    save_model(item_cf, "item_cf")

    # 3c. Content-Based
    print("\n[3/6] Content-Based Filtering")
    content_model = ContentBasedRecommender(max_features=config.CB_MAX_FEATURES)
    content_model.fit(data["train_matrix"], items_df, data["item_map"])
    models["content_based"] = content_model
    save_model(content_model, "content_based")

    # 3d. SVD (optional dependency)
    print("\n[4/6] SVD Matrix Factorization (Surprise)")
    try:
        svd_model = SVDRecommender(
            n_factors=config.SVD_N_FACTORS,
            n_epochs=config.SVD_N_EPOCHS,
            lr=config.SVD_LR,
            reg=config.SVD_REG,
        )
        svd_model.fit(data["train_df"])
        models["svd"] = svd_model
        save_model(svd_model, "svd")
    except ImportError as e:
        print(f"  [!] Skipped: Surprise is not available ({e})")

    # 3e. Neural CF
    print("\n[5/6] Neural Collaborative Filtering (PyTorch)")
    ncf_model = NeuralCFRecommender(
        n_users=data["n_users"],
        n_items=data["n_items"],
        emb_dim=config.NCF_EMBEDDING_DIM,
        hidden_layers=config.NCF_HIDDEN_LAYERS,
        dropout=config.NCF_DROPOUT,
        lr=config.NCF_LR,
        epochs=config.NCF_EPOCHS,
        batch_size=config.NCF_BATCH_SIZE,
    )
    ncf_model.fit(data["train_df"], val_df=data["test_df"])
    models["ncf"] = ncf_model
    save_model(ncf_model, "ncf")

    # 3f. Hybrid
    print("\n[6/6] Hybrid Recommender (CF + CB)")
    hybrid_model = HybridRecommender(
        cf_model=item_cf,
        cb_model=content_model,
        cf_weight=config.HYBRID_CF_WEIGHT,
        cb_weight=config.HYBRID_CB_WEIGHT,
    )
    hybrid_model.fit(data["train_matrix"])
    models["hybrid"] = hybrid_model
    save_model(hybrid_model, "hybrid")

    # ========================================================
    # STEP 4: Evaluate All Models
    # ========================================================
    print("\n" + "=" * 60)
    print("STEP 4: Evaluate All Models")
    print("=" * 60)

    results = []

    eval_names = {
        "user_cf": "User-Based CF",
        "item_cf": "Item-Based CF",
        "content_based": "Content-Based",
        "svd": "SVD (Surprise)",
        "ncf": "NCF (PyTorch)",
        "hybrid": "Hybrid",
    }

    for key, model in models.items():
        name = eval_names.get(key, key)
        try:
            result = full_evaluation(
                model, data["test_df"], data["train_matrix"],
                model_name=name, sample_size=5000, k=config.TOP_K,
            )
            results.append(result)
        except Exception as e:
            print(f"  [!] Evaluation failed for {name}: {e}")

    # ========================================================
    # STEP 5: Print Comparison
    # ========================================================
    print_comparison_table(results)

    # ========================================================
    # STEP 6: Sample Recommendations
    # ========================================================
    print("=" * 60)
    print("STEP 6: Sample Recommendations")
    print("=" * 60)

    # Pick a random test user
    test_user_idx = data["test_df"]["user_idx"].iloc[0]

    for key in ["svd", "ncf", "hybrid"]:
        if key in models:
            name = eval_names.get(key, key)
            try:
                show_sample_recommendations(
                    models[key], data, items_df, name,
                    user_idx=test_user_idx, n=10,
                )
            except Exception as e:
                print(f"  [!] Recommendation failed for {name}: {e}")

    # ========================================================
    # DONE
    # ========================================================
    total_time = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"✅ PIPELINE COMPLETE — Total time: {total_time:.1f}s")
    print("=" * 60)
    print(f"\nModels saved to: {config.MODEL_DIR}/")
    print(f"Start API: python -m api.app")
    example_model = "svd" if "svd" in models else "hybrid"
    print(f"Then visit: http://localhost:{config.API_PORT}/recommend?user_id=42&n=5&model={example_model}")
    print()


if __name__ == "__main__":
    main()

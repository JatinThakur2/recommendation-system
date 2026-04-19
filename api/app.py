"""
Flask REST API for Recommendation System.
Serves trained models via HTTP endpoints.
Author: Jatin Thakur | Roll No: 255030001

Usage:
    python -m api.app

Endpoints:
    GET /                       → API info
    GET /models                 → List available models
    GET /recommend?user_id=X&n=Y&model=Z  → Get recommendations
    GET /predict?user_id=X&item_id=Y&model=Z → Predict single rating
    GET /evaluate?model=X       → Get evaluation metrics
"""

import os
import sys
import json
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from flask import Flask, request, jsonify

app = Flask(__name__)

# ============================================================
# GLOBAL STATE
# ============================================================
loaded_models = {}
data_context = {}


def load_all_models():
    """Load saved models and data context from disk."""
    global loaded_models, data_context

    model_dir = config.MODEL_DIR
    context_path = os.path.join(model_dir, "data_context.pkl")

    if os.path.exists(context_path):
        with open(context_path, "rb") as f:
            data_context = pickle.load(f)
        print(f"[✓] Loaded data context")
    else:
        print("[!] No data context found. Run main.py first.")

    # Load each saved model
    model_files = {
        "user_cf": "user_cf.pkl",
        "item_cf": "item_cf.pkl",
        "content_based": "content_based.pkl",
        "svd": "svd.pkl",
        "hybrid": "hybrid.pkl",
    }

    for name, filename in model_files.items():
        path = os.path.join(model_dir, filename)
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    loaded_models[name] = pickle.load(f)
                print(f"[✓] Loaded model: {name}")
            except Exception as e:
                print(f"[!] Failed to load {name}: {e}")

    # NCF model (PyTorch — load separately)
    ncf_path = os.path.join(model_dir, "ncf.pkl")
    if os.path.exists(ncf_path):
        try:
            with open(ncf_path, "rb") as f:
                loaded_models["ncf"] = pickle.load(f)
            print(f"[✓] Loaded model: ncf")
        except Exception as e:
            print(f"[!] Failed to load ncf: {e}")


# ============================================================
# ROUTES
# ============================================================
@app.route("/")
def index():
    """API info."""
    return jsonify({
        "name": "Recommendation System API",
        "author": "Jatin Thakur (Roll No: 255030001)",
        "version": "1.0",
        "endpoints": {
            "GET /models": "List available models",
            "GET /recommend": "Get recommendations (params: user_id, n, model)",
            "GET /predict": "Predict rating (params: user_id, item_id, model)",
        },
        "available_models": list(loaded_models.keys()),
    })


@app.route("/models")
def list_models():
    """List all loaded models."""
    return jsonify({
        "models": list(loaded_models.keys()),
        "count": len(loaded_models),
    })


@app.route("/recommend")
def recommend():
    """
    Get top-N recommendations for a user.

    Query params:
        user_id (int): Original user ID
        n (int): Number of recommendations (default: 10)
        model (str): Model to use (default: hybrid)
    """
    try:
        user_id = int(request.args.get("user_id", 0))
        n = int(request.args.get("n", 10))
        model_name = request.args.get("model", "hybrid")
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid parameters: {e}"}), 400

    if model_name not in loaded_models:
        return jsonify({
            "error": f"Model '{model_name}' not found",
            "available": list(loaded_models.keys()),
        }), 404

    model = loaded_models[model_name]

    # Map original user_id to internal index
    user_map = data_context.get("user_map", {})
    if user_id not in user_map:
        return jsonify({"error": f"User {user_id} not found"}), 404

    user_idx = user_map[user_id]

    try:
        recs = model.recommend(user_idx, n=n)

        # Map item indices back to original IDs
        reverse_item = data_context.get("reverse_item_map", {})
        item_titles = data_context.get("item_titles", {})

        results = []
        for item_idx, score in recs:
            original_id = reverse_item.get(item_idx, item_idx)
            results.append({
                "item_id": int(original_id),
                "title": item_titles.get(original_id, f"Item {original_id}"),
                "predicted_rating": round(float(score), 3),
            })

        return jsonify({
            "user_id": user_id,
            "model": model_name,
            "recommendations": results,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict")
def predict():
    """
    Predict a single user-item rating.

    Query params:
        user_id (int): Original user ID
        item_id (int): Original item ID
        model (str): Model to use (default: hybrid)
    """
    try:
        user_id = int(request.args["user_id"])
        item_id = int(request.args["item_id"])
        model_name = request.args.get("model", "hybrid")
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Missing or invalid parameters: {e}"}), 400

    if model_name not in loaded_models:
        return jsonify({"error": f"Model '{model_name}' not found"}), 404

    user_map = data_context.get("user_map", {})
    item_map = data_context.get("item_map", {})

    if user_id not in user_map:
        return jsonify({"error": f"User {user_id} not found"}), 404
    if item_id not in item_map:
        return jsonify({"error": f"Item {item_id} not found"}), 404

    user_idx = user_map[user_id]
    item_idx = item_map[item_id]

    try:
        pred = loaded_models[model_name].predict(user_idx, item_idx)
        return jsonify({
            "user_id": user_id,
            "item_id": item_id,
            "model": model_name,
            "predicted_rating": round(float(pred), 3),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "models_loaded": len(loaded_models)})


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("RECOMMENDATION SYSTEM API")
    print("=" * 60)
    load_all_models()
    print(f"\nStarting server on http://{config.API_HOST}:{config.API_PORT}")
    print("Endpoints:")
    print(f"  GET http://localhost:{config.API_PORT}/")
    print(f"  GET http://localhost:{config.API_PORT}/models")
    print(f"  GET http://localhost:{config.API_PORT}/recommend?user_id=42&n=5&model=svd")
    print(f"  GET http://localhost:{config.API_PORT}/predict?user_id=42&item_id=50&model=svd")
    print()
    app.run(host=config.API_HOST, port=config.API_PORT, debug=config.API_DEBUG)

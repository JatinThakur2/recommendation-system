"""
Global Configuration for Recommendation System Project
Author: Jatin Thakur | Roll No: 255030001
"""

import os

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MOVIELENS_DIR = os.path.join(DATA_DIR, "ml-100k")
RATINGS_FILE = os.path.join(MOVIELENS_DIR, "u.data")
ITEMS_FILE = os.path.join(MOVIELENS_DIR, "u.item")
USERS_FILE = os.path.join(MOVIELENS_DIR, "u.user")

# ============================================================
# DATA SETTINGS
# ============================================================
TEST_SIZE = 0.2
RANDOM_STATE = 42
MIN_USER_RATINGS = 5      # Minimum ratings per user to keep
MIN_ITEM_RATINGS = 3      # Minimum ratings per item to keep

# ============================================================
# MODEL HYPERPARAMETERS
# ============================================================

# User-Based & Item-Based CF
CF_K_NEIGHBORS = 30       # Number of nearest neighbors
CF_SIMILARITY = "cosine"  # "cosine" or "pearson"

# SVD (Surprise)
SVD_N_FACTORS = 100       # Latent dimensions
SVD_N_EPOCHS = 30         # Training iterations
SVD_LR = 0.005            # Learning rate
SVD_REG = 0.02            # Regularization term

# Neural Collaborative Filtering
NCF_EMBEDDING_DIM = 64    # Embedding size for users/items
NCF_HIDDEN_LAYERS = [128, 64, 32]  # MLP hidden layer sizes
NCF_DROPOUT = 0.2
NCF_LR = 0.001
NCF_EPOCHS = 30
NCF_BATCH_SIZE = 256

# Hybrid
HYBRID_CF_WEIGHT = 0.6    # Weight for collaborative filtering
HYBRID_CB_WEIGHT = 0.4    # Weight for content-based

# Content-Based
CB_MAX_FEATURES = 5000    # Max TF-IDF features

# ============================================================
# EVALUATION
# ============================================================
TOP_K = 10                # For Precision@K, Recall@K
RATING_THRESHOLD = 3.5    # Threshold to consider a rating "relevant"

# ============================================================
# API
# ============================================================
API_HOST = "0.0.0.0"
API_PORT = 5000
API_DEBUG = True

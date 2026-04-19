# 🎬 Building a Recommendation System from Scratch

**Author:** Jatin Thakur | **Roll No:** 255030001

A complete, production-ready recommendation system built from scratch in Python.  
Implements 6 different approaches — from basic collaborative filtering to deep learning — with evaluation, comparison, and REST API deployment.

---

## 📁 Project Structure

```
recsys_project/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── setup.py                   # Package installer
├── config.py                  # Global configuration
├── main.py                    # 🚀 Run everything with one command
│
├── data/                      # Datasets (auto-downloaded)
│   └── download_data.py       # Dataset downloader script
│
├── src/                       # Core recommendation algorithms
│   ├── __init__.py
│   ├── data_loader.py         # Load & preprocess MovieLens data
│   ├── preprocessing.py       # Data cleaning, splitting, matrix building
│   ├── user_based_cf.py       # User-Based Collaborative Filtering
│   ├── item_based_cf.py       # Item-Based Collaborative Filtering
│   ├── content_based.py       # Content-Based Filtering (TF-IDF)
│   ├── svd_model.py           # Matrix Factorization (SVD via Surprise)
│   ├── neural_cf.py           # Neural Collaborative Filtering (PyTorch)
│   ├── hybrid.py              # Hybrid Recommender (CF + CB)
│   └── evaluation.py          # RMSE, MAE, Precision@K, Recall@K, NDCG
│
├── api/                       # REST API
│   ├── __init__.py
│   └── app.py                 # Flask API server
│
├── notebooks/                 # Jupyter notebooks for exploration
│   └── exploration.py         # EDA script (can run standalone)
│
├── models/                    # Saved trained models
│   └── .gitkeep
│
└── tests/                     # Unit tests
    └── test_models.py
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone <this-repo>
cd recsys_project

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# Git Bash on Windows:
# source venv/Scripts/activate
# PowerShell on Windows:
# .\venv\Scripts\Activate.ps1
# CMD on Windows:
# venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt

# Optional: enable SVD (Surprise) model
# On Windows, this needs Microsoft C++ Build Tools installed.
# pip install scikit-surprise
```

### 2. Run Everything (One Command)

```bash
python main.py
```

This will:

1. ✅ Download the MovieLens 100K dataset automatically
2. ✅ Preprocess data (clean, split, build matrices)
3. ✅ Train all 6 models (User-CF, Item-CF, Content-Based, SVD, NCF, Hybrid)
4. ✅ Evaluate each model (RMSE, MAE, Precision@10, Recall@10)
5. ✅ Print a comparison table
6. ✅ Save trained models to `models/`
7. ✅ Generate sample recommendations for a test user

### 3. Run the API Server

```bash
python -m api.app
```

Then test with:

```bash
curl "http://localhost:5000/recommend?user_id=42&n=5&model=hybrid"
curl "http://localhost:5000/models"
curl "http://localhost:5000/predict?user_id=42&item_id=50&model=hybrid"
```

---

## 🧪 Run Individual Components

```bash
# Download data only
python -m data.download_data

# Run EDA / exploration
python -m notebooks.exploration

# Run full training pipeline (recommended)
python main.py

# Optional: enable and use SVD model
# pip install scikit-surprise

# Run tests
# pip install pytest
python -m pytest tests/ -v
```

---

## 📊 Models Implemented

| #   | Model         | Approach                                      | Key Library  |
| --- | ------------- | --------------------------------------------- | ------------ |
| 1   | User-Based CF | Memory-based, cosine similarity between users | scikit-learn |
| 2   | Item-Based CF | Memory-based, cosine similarity between items | scikit-learn |
| 3   | Content-Based | TF-IDF on movie genres + tags                 | scikit-learn |
| 4   | SVD           | Matrix factorization with latent factors      | surprise     |
| 5   | Neural CF     | Deep learning with user/item embeddings       | PyTorch      |
| 6   | Hybrid        | Weighted CF + CB with cold-start switching    | Custom       |

---

## 📈 Expected Results (MovieLens 100K)

| Model          | RMSE  | MAE   | Precision@10 | Training Time |
| -------------- | ----- | ----- | ------------ | ------------- |
| User-Based CF  | ~0.98 | ~0.77 | ~0.31        | ~12s          |
| Item-Based CF  | ~0.96 | ~0.75 | ~0.34        | ~9s           |
| Content-Based  | ~1.02 | ~0.81 | ~0.28        | ~3s           |
| SVD (Surprise) | ~0.93 | ~0.73 | ~0.35        | ~5s           |
| NCF (PyTorch)  | ~0.91 | ~0.72 | ~0.37        | ~45s          |
| Hybrid         | ~0.92 | ~0.72 | ~0.37        | ~18s          |

_Results may vary slightly due to random initialization._

---

## 🔧 Configuration

Edit `config.py` to change:

- Dataset paths
- Train/test split ratio
- Model hyperparameters (k neighbors, SVD factors, NCF architecture)
- API port

---

## 📚 References (IEEE Format)

1. F. Ricci et al., "Introduction to Recommender Systems Handbook," Springer, 2011.
2. B. Sarwar et al., "Item-based collaborative filtering," Proc. WWW, 2001.
3. M. J. Pazzani and D. Billsus, "Content-Based Recommendation Systems," Springer, 2007.
4. Y. Koren et al., "Matrix Factorization Techniques for Recommender Systems," Computer, 2009.
5. X. He et al., "Neural Collaborative Filtering," Proc. WWW, 2017.
6. R. Burke, "Hybrid Recommender Systems," User Model. User-Adapt. Interact., 2002.

---

## 📝 License

This project is for educational and academic purposes.

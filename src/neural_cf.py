"""
Neural Collaborative Filtering (NCF) — PyTorch implementation.
Replaces the dot-product in matrix factorization with neural network layers.
Author: Jatin Thakur | Roll No: 255030001

Reference:
    X. He et al., "Neural Collaborative Filtering,"
    Proc. 26th Int. Conf. WWW, 2017.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# DATASET
# ============================================================
class RatingsDataset(Dataset):
    """PyTorch Dataset for user-item ratings."""

    def __init__(self, user_indices, item_indices, ratings):
        self.users = torch.LongTensor(user_indices)
        self.items = torch.LongTensor(item_indices)
        self.ratings = torch.FloatTensor(ratings)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]


# ============================================================
# MODEL
# ============================================================
class NCFModel(nn.Module):
    """
    Neural Collaborative Filtering model.

    Architecture:
        - User embedding + Item embedding → Concatenate
        - MLP layers with ReLU and Dropout
        - Output layer → predicted rating
    """

    def __init__(self, n_users, n_items, emb_dim=64, hidden_layers=None, dropout=0.2):
        super().__init__()
        hidden_layers = hidden_layers or [128, 64, 32]

        # Embedding layers
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)

        # Initialize with Xavier
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

        # MLP layers
        layers = []
        in_dim = emb_dim * 2
        for h_dim in hidden_layers:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, user_ids, item_ids):
        u_emb = self.user_emb(user_ids)
        i_emb = self.item_emb(item_ids)
        x = torch.cat([u_emb, i_emb], dim=-1)
        return self.mlp(x).squeeze(-1)


# ============================================================
# RECOMMENDER WRAPPER
# ============================================================
class NeuralCFRecommender:
    """
    Neural Collaborative Filtering recommender.

    Wraps the PyTorch model with train/predict/recommend interface.
    """

    def __init__(self, n_users, n_items, emb_dim=64, hidden_layers=None,
                 dropout=0.2, lr=0.001, epochs=30, batch_size=256):
        self.n_users = n_users
        self.n_items = n_items
        self.emb_dim = emb_dim
        self.hidden_layers = hidden_layers or [128, 64, 32]
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.train_matrix = None
        self.is_fitted = False

    def fit(self, train_df, val_df=None):
        """
        Train the NCF model.

        Args:
            train_df: DataFrame with [user_idx, item_idx, rating]
            val_df: Optional validation DataFrame
        """
        print(f"  [NCF] Training on {self.device} (emb={self.emb_dim}, "
              f"layers={self.hidden_layers}, epochs={self.epochs})...")

        # Create model
        self.model = NCFModel(
            self.n_users, self.n_items, self.emb_dim,
            self.hidden_layers, self.dropout
        ).to(self.device)

        # Dataset & DataLoader
        train_dataset = RatingsDataset(
            train_df["user_idx"].values,
            train_df["item_idx"].values,
            train_df["rating"].values,
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )

        val_loader = None
        if val_df is not None and len(val_df) > 0:
            val_dataset = RatingsDataset(
                val_df["user_idx"].values,
                val_df["item_idx"].values,
                val_df["rating"].values,
            )
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        # Optimizer & Loss
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        # Training loop
        best_val_loss = float("inf")
        patience = 5
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            n_batches = 0

            for users, items, ratings in train_loader:
                users = users.to(self.device)
                items = items.to(self.device)
                ratings = ratings.to(self.device)

                preds = self.model(users, items)
                loss = loss_fn(preds, ratings)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / n_batches

            # Validation
            val_str = ""
            if val_loader:
                val_loss = self._evaluate_loss(val_loader, loss_fn)
                val_str = f" | Val Loss: {val_loss:.4f}"

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  [NCF] Early stopping at epoch {epoch + 1}")
                        break

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    Epoch {epoch + 1}/{self.epochs} — Loss: {avg_loss:.4f}{val_str}")

        self.is_fitted = True
        print(f"  [NCF] ✓ Fitted")

    def _evaluate_loss(self, data_loader, loss_fn):
        """Compute average loss on a dataset."""
        self.model.eval()
        total_loss = 0
        n_batches = 0
        with torch.no_grad():
            for users, items, ratings in data_loader:
                users = users.to(self.device)
                items = items.to(self.device)
                ratings = ratings.to(self.device)
                preds = self.model(users, items)
                total_loss += loss_fn(preds, ratings).item()
                n_batches += 1
        return total_loss / max(n_batches, 1)

    def predict(self, user_idx, item_idx):
        """Predict a single user-item rating."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")

        self.model.eval()
        with torch.no_grad():
            u = torch.LongTensor([user_idx]).to(self.device)
            i = torch.LongTensor([item_idx]).to(self.device)
            pred = self.model(u, i).item()
        return np.clip(pred, 1.0, 5.0)

    def predict_batch(self, user_item_pairs):
        """Predict ratings for multiple (user, item) pairs."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")

        users = [p[0] for p in user_item_pairs]
        items = [p[1] for p in user_item_pairs]

        self.model.eval()
        with torch.no_grad():
            u = torch.LongTensor(users).to(self.device)
            i = torch.LongTensor(items).to(self.device)
            preds = self.model(u, i).cpu().numpy()
        return np.clip(preds, 1.0, 5.0)

    def recommend(self, user_idx, n=10, rated_items=None):
        """Get top-N recommendations for a user."""
        rated = rated_items or set()

        candidates = [i for i in range(self.n_items) if i not in rated]
        if not candidates:
            return []

        pairs = [(user_idx, i) for i in candidates]
        preds = self.predict_batch(pairs)

        scored = list(zip(candidates, preds))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n]

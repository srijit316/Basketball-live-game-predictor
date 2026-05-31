"""Neural network (PyTorch) and XGBoost model definitions for win probability.

Both models take 13 features and output a probability in [0, 1].
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_NAMES


# =============================================================================
# Neural Network
# =============================================================================

class WinProbabilityNet(nn.Module):
    """Simple feedforward network for win probability prediction.

    Architecture: 13 → 64 (ReLU, BN, Dropout) → 32 → 16 → 1 (Sigmoid)
    """

    def __init__(self, input_dim: int = 13, dropout: float = 0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def train_neural_net(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 200,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 10,
    device: str | None = None,
) -> tuple[WinProbabilityNet, StandardScaler, dict]:
    """Train the neural network with early stopping.

    Args:
        X_train, y_train: Training features and labels.
        X_val, y_val: Validation features and labels.
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        lr: Learning rate for Adam optimizer.
        patience: Early stopping patience (epochs without improvement).
        device: PyTorch device (auto-detected if None).

    Returns:
        (model, scaler, history) where history contains train/val loss per epoch.
    """
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)

    # Convert to tensors
    X_train_t = torch.from_numpy(X_train_scaled).to(device)
    y_train_t = torch.from_numpy(y_train.astype(np.float32)).to(device)
    X_val_t = torch.from_numpy(X_val_scaled).to(device)
    y_val_t = torch.from_numpy(y_val.astype(np.float32)).to(device)

    model = WinProbabilityNet(input_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    wait = 0

    dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        # Training
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / n_batches

        # Validation
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = criterion(val_preds, y_val_t).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.cpu()
    model.eval()

    return model, scaler, history


def predict_neural_net(
    model: WinProbabilityNet,
    scaler: StandardScaler,
    X: np.ndarray,
) -> np.ndarray:
    """Run inference with the neural network.

    Returns array of win probabilities.
    """
    X_scaled = scaler.transform(X).astype(np.float32)
    X_t = torch.from_numpy(X_scaled)
    model.eval()
    with torch.no_grad():
        preds = model(X_t).numpy()
    return preds


# =============================================================================
# XGBoost
# =============================================================================

def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_depth: int = 6,
    lr: float = 0.1,
    n_estimators: int = 500,
    early_stopping_rounds: int = 20,
) -> tuple:
    """Train an XGBoost classifier for win probability.

    Returns (model, feature_importances_dict).
    """
    import xgboost as xgb

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        max_depth=max_depth,
        learning_rate=lr,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        eval_metric="logloss",
        use_label_encoder=False,
        verbosity=1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=20,
    )

    importances = dict(zip(FEATURE_NAMES, model.feature_importances_))
    return model, importances


def predict_xgboost(model, X: np.ndarray) -> np.ndarray:
    """Run inference with XGBoost model. Returns probabilities."""
    return model.predict_proba(X)[:, 1]


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> dict:
    """Compute evaluation metrics for a probability model.

    Returns dict with accuracy, log_loss, brier_score.
    """
    y_class = (y_pred >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_class)
    ll = log_loss(y_true, y_pred)
    brier = brier_score_loss(y_true, y_pred)

    print(f"\n{model_name} Results:")
    print(f"  Accuracy:    {acc:.4f}")
    print(f"  Log Loss:    {ll:.4f}")
    print(f"  Brier Score: {brier:.4f}")

    return {"accuracy": acc, "log_loss": ll, "brier_score": brier}


def get_calibration_data(
    y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Compute calibration curve data.

    Returns (fraction_of_positives, mean_predicted_value).
    """
    return calibration_curve(y_true, y_pred, n_bins=n_bins)


# =============================================================================
# Save / Load
# =============================================================================

def save_neural_net(
    model: WinProbabilityNet,
    scaler: StandardScaler,
    filepath: str = "data/processed/neural_net.pt",
):
    """Save neural net model and scaler."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }, filepath)


def load_neural_net(
    filepath: str = "data/processed/neural_net.pt",
) -> tuple[WinProbabilityNet, StandardScaler]:
    """Load neural net model and scaler."""
    checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
    model = WinProbabilityNet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = checkpoint["scaler_mean"]
    scaler.scale_ = checkpoint["scaler_scale"]
    scaler.n_features_in_ = len(scaler.mean_)

    return model, scaler


def save_xgboost(model, filepath: str = "data/processed/xgboost_model.json"):
    """Save XGBoost model."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(filepath)


def load_xgboost(filepath: str = "data/processed/xgboost_model.json"):
    """Load XGBoost model."""
    import xgboost as xgb
    model = xgb.XGBClassifier()
    model.load_model(filepath)
    return model


# =============================================================================
# Data splitting
# =============================================================================

def chronological_split(
    df: pd.DataFrame,
    event_ids_file: str = "data/raw/event_ids.json",
    split_fraction: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data chronologically by event order.

    Uses the order in which event IDs were collected (chronological by game date).
    First split_fraction of games go to train, rest to test.
    """
    import json

    # Get unique event IDs in order
    unique_events = df["event_id"].unique()

    # Try to use the ordered event_ids file for chronological ordering
    event_ids_path = Path(event_ids_file)
    if event_ids_path.exists():
        with open(event_ids_path) as f:
            ordered_ids = json.load(f)
        # Filter to only those in our dataset
        ordered_ids = [eid for eid in ordered_ids if eid in set(unique_events)]
    else:
        ordered_ids = list(unique_events)

    split_idx = int(len(ordered_ids) * split_fraction)
    train_ids = set(ordered_ids[:split_idx])
    test_ids = set(ordered_ids[split_idx:])

    train_df = df[df["event_id"].isin(train_ids)].copy()
    test_df = df[df["event_id"].isin(test_ids)].copy()

    print(f"Train: {len(train_df)} rows ({len(train_ids)} games)")
    print(f"Test:  {len(test_df)} rows ({len(test_ids)} games)")

    return train_df, test_df

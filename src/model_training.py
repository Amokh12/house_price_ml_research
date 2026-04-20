# src/model_training.py
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import joblib

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    FEATURE_DATA_PARQUET,
    MODELS_DIR,
    RESULTS_DIR,
    RANDOM_SEED,
    TEST_SIZE,
    TIME_AWARE_SPLIT,
    TIME_SPLIT_CUTOFF,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TRAIN_ONLY_COUNT_FEATURES,
    TARGET_COL,
    LOG_TARGET,
    LOG_TARGET_COL,
    SCALE_NUMERIC,
    RIDGE_PARAMS,
    RF_PARAMS,
    MLP_PARAMS,
    DATA_FILTER,
    POSTCODE_REDUCED_COL,
)


# -----------------------
# Helpers
# -----------------------
def _safe_path_display(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except Exception:
        return path.name


def load_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            "Feature dataset not found. Please run feature engineering first "
            "(python -m src.feature_engineering)."
        )
    return pd.read_parquet(path)


def get_target_column() -> str:
    return LOG_TARGET_COL if LOG_TARGET else TARGET_COL


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


# -----------------------
# Train-only frequency/count features
# -----------------------
def add_frequency_features_from_train(
    train_df: pd.DataFrame,
    apply_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create count/frequency features using counts fit on train_df only,
    then map those counts into apply_df.

    Unseen categories in apply_df receive 0.
    """
    out = apply_df.copy()

    feature_specs = [
        ("district", "district_txn_count"),
        (POSTCODE_REDUCED_COL, "postcode_district_txn_count"),
        ("postcode_area", "postcode_area_txn_count"),
    ]

    for key_col, out_col in feature_specs:
        if key_col not in train_df.columns or key_col not in apply_df.columns:
            continue

        train_key = train_df[key_col].astype("string").fillna("MISSING")
        apply_key = apply_df[key_col].astype("string").fillna("MISSING")

        counts = train_key.value_counts(dropna=False)
        out[out_col] = apply_key.map(counts).fillna(0).astype("int32")

    return out


# -----------------------
# Leakage-safe target encoding
# -----------------------
class TargetEncoder(BaseEstimator, TransformerMixin):
    """
    Train-only mean target encoder.

    - Adds numeric columns: <col>_te
    - Uses global mean for unseen/missing
    - Uses smoothing to reduce overfitting on low-count categories
    """

    def __init__(self, cols: List[str], smoothing: float = 20.0):
        self.cols = cols
        self.smoothing = float(smoothing)
        self.global_mean_: Optional[float] = None
        self.maps_: Dict[str, pd.Series] = {}

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        X = X.copy()
        y = pd.Series(y, index=X.index, name="_y")
        self.global_mean_ = float(y.mean())

        for c in self.cols:
            key = X[c].astype("string").fillna("MISSING")
            stats = y.groupby(key).agg(["mean", "count"])
            smooth = (stats["count"] * stats["mean"] + self.smoothing * self.global_mean_) / (
                stats["count"] + self.smoothing
            )
            self.maps_[c] = smooth

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.global_mean_ is None:
            raise RuntimeError("TargetEncoder must be fit before transform().")

        X = X.copy()
        for c in self.cols:
            key = X[c].astype("string").fillna("MISSING")
            X[f"{c}_te"] = key.map(self.maps_[c]).fillna(self.global_mean_).astype("float32")
        return X


# -----------------------
# Split
# -----------------------
def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Either random split or time-aware split.
    """
    if TIME_AWARE_SPLIT:
        if TIME_SPLIT_CUTOFF is None:
            raise ValueError("TIME_AWARE_SPLIT=True but TIME_SPLIT_CUTOFF is None in config.py")

        cutoff = pd.to_datetime(TIME_SPLIT_CUTOFF)
        df = df.sort_values("date_of_transfer")
        train_df = df[df["date_of_transfer"] < cutoff].copy()
        test_df = df[df["date_of_transfer"] >= cutoff].copy()
        return train_df, test_df

    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    return train_df.copy(), test_df.copy()


# -----------------------
# Preprocessor builder
# -----------------------
def build_preprocessor(cat_features: List[str], num_features: List[str]) -> ColumnTransformer:
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    if num_features:
        numeric_transformer = StandardScaler() if SCALE_NUMERIC else "passthrough"
    else:
        numeric_transformer = "passthrough"

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, cat_features),
            ("num", numeric_transformer, num_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# -----------------------
# Model trainers
# -----------------------
def train_ridge(X_train: pd.DataFrame, y_train: np.ndarray, preprocessor: ColumnTransformer) -> Pipeline:
    model = Ridge(**RIDGE_PARAMS)
    pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    return pipe


def train_random_forest(X_train: pd.DataFrame, y_train: np.ndarray, preprocessor: ColumnTransformer) -> Pipeline:
    model = RandomForestRegressor(**RF_PARAMS)
    pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    return pipe


# -----------------------
# PyTorch MLP
# -----------------------
class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_layers: List[int], dropout: float):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim

        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h

        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def train_mlp(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    preprocessor: ColumnTransformer,
) -> Tuple[MLPRegressor, ColumnTransformer, List[float], List[float]]:
    preprocessor.fit(X_train)
    Xtr = preprocessor.transform(X_train).astype(np.float32)
    Xva = preprocessor.transform(X_val).astype(np.float32)

    ytr = y_train.astype(np.float32)
    yva = y_val.astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    val_ds = TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva))

    train_loader = DataLoader(train_ds, batch_size=MLP_PARAMS["batch_size"], shuffle=True)
    train_eval_loader = DataLoader(train_ds, batch_size=MLP_PARAMS["batch_size"], shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=MLP_PARAMS["batch_size"], shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MLPRegressor(
        input_dim=Xtr.shape[1],
        hidden_layers=MLP_PARAMS["hidden_layers"],
        dropout=MLP_PARAMS["dropout"],
    ).to(device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=MLP_PARAMS["learning_rate"],
        weight_decay=MLP_PARAMS["weight_decay"],
    )
    loss_fn = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    patience = int(MLP_PARAMS["early_stopping_patience"])
    patience_left = patience

    train_losses: List[float] = []
    val_losses: List[float] = []

    def evaluate_loader(
        model: MLPRegressor,
        loader: DataLoader,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        model.eval()
        total_loss = 0.0
        preds = []
        true = []

        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = loss_fn(pred, yb)

                total_loss += loss.item() * xb.size(0)
                preds.append(pred.cpu().numpy())
                true.append(yb.cpu().numpy())

        total_loss /= len(loader.dataset)
        preds_arr = np.concatenate(preds)
        true_arr = np.concatenate(true)
        return float(total_loss), preds_arr, true_arr

    for _epoch in range(int(MLP_PARAMS["epochs"])):
        # Optimisation pass
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

        # Comparable losses: both computed in eval mode after the epoch
        train_eval_loss, _, _ = evaluate_loader(model, train_eval_loader)
        val_eval_loss, vp, vt = evaluate_loader(model, val_loader)

        train_losses.append(train_eval_loss)
        val_losses.append(val_eval_loss)

        val_rmse = rmse(vt, vp)

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1

        if patience_left <= 0:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, preprocessor, train_losses, val_losses


def predict_mlp(model: MLPRegressor, preprocessor: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    Xn = preprocessor.transform(X).astype(np.float32)
    xb = torch.from_numpy(Xn).to(device)

    with torch.no_grad():
        preds = model(xb).cpu().numpy()

    return preds


def save_metrics_row(metrics_path: Path, row: Dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    df_row = pd.DataFrame([row])
    if metrics_path.exists():
        df_existing = pd.read_csv(metrics_path)
        df_out = pd.concat([df_existing, df_row], ignore_index=True)
    else:
        df_out = df_row
    df_out.to_csv(metrics_path, index=False)


def main() -> None:
    df = load_features(FEATURE_DATA_PARQUET)
    target = get_target_column()

    exclude = {"price", "log_price"}
    if "date_of_transfer" in df.columns:
        exclude.add("date_of_transfer")

    feature_cols = [c for c in df.columns if c not in exclude]

    # Outer split: shared train/test for all models
    train_df, test_df = split_data(df)

    X_train_base = train_df[feature_cols].copy()
    y_train = train_df[target].to_numpy()
    X_test_base = test_df[feature_cols].copy()
    y_test = test_df[target].to_numpy()

    # -----------------------
    # Add count features using TRAIN ONLY
    # -----------------------
    X_train_base = add_frequency_features_from_train(X_train_base, X_train_base)
    X_test_base = add_frequency_features_from_train(X_train_base, X_test_base)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = RESULTS_DIR / "metrics.csv"
    preds_path = RESULTS_DIR / "test_predictions.csv"
    test_keys_path = RESULTS_DIR / "test_keys.csv"
    mlp_history_path = RESULTS_DIR / "mlp_training_history.csv"

    key_cols = [
        c for c in [
            "district",
            "property_type",
            "tenure",
            POSTCODE_REDUCED_COL,
            "postcode_area",
            "month",
            "year",
        ]
        if c in X_test_base.columns
    ]
    test_keys = X_test_base[key_cols].copy()
    test_keys.to_csv(test_keys_path, index=False)

    run_meta_common = {
        "rows_total": len(df),
        "rows_train": len(train_df),
        "rows_test": len(test_df),
        "target": target,
        "county_filter": DATA_FILTER.county,
        "district_filter": DATA_FILTER.district,
        "date_min": DATA_FILTER.date_min,
        "date_max": DATA_FILTER.date_max,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
    }

    # Count features now exist only after train-based fitting
    count_features_present = [c for c in TRAIN_ONLY_COUNT_FEATURES if c in X_train_base.columns]

    # -----------------------
    # 1) Ridge
    # -----------------------
    ridge_cat = list(CATEGORICAL_FEATURES)
    ridge_num = list(NUMERIC_FEATURES) + count_features_present

    ridge_prep = build_preprocessor(cat_features=ridge_cat, num_features=ridge_num)
    ridge = train_ridge(X_train_base, y_train, preprocessor=ridge_prep)
    ridge_pred = ridge.predict(X_test_base)
    ridge_metrics = compute_metrics(y_test, ridge_pred)

    ridge_path = MODELS_DIR / "ridge.joblib"
    joblib.dump(ridge, ridge_path)

    save_metrics_row(
        metrics_path,
        {**run_meta_common, "model": "ridge", "encoding": "onehot", **ridge_metrics},
    )

    # -----------------------
    # 2) Random Forest
    # Target encoder fit on OUTER TRAIN only, which is correct for final test evaluation
    # -----------------------
    te_cols = [c for c in ["district", POSTCODE_REDUCED_COL] if c in X_train_base.columns]
    encoder_rf = TargetEncoder(cols=te_cols, smoothing=20.0).fit(X_train_base, y_train)

    X_train_te_rf = encoder_rf.transform(X_train_base)
    X_test_te_rf = encoder_rf.transform(X_test_base)

    te_numeric = [f"{c}_te" for c in te_cols]
    te_cat = [c for c in CATEGORICAL_FEATURES if c not in te_cols]
    te_num = list(NUMERIC_FEATURES) + count_features_present + te_numeric

    te_path = MODELS_DIR / "target_encoder.joblib"
    joblib.dump(encoder_rf, te_path)

    rf_prep = build_preprocessor(cat_features=te_cat, num_features=te_num)
    rf = train_random_forest(X_train_te_rf, y_train, preprocessor=rf_prep)
    rf_pred = rf.predict(X_test_te_rf)
    rf_metrics = compute_metrics(y_test, rf_pred)

    rf_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(rf, rf_path)

    save_metrics_row(
        metrics_path,
        {
            **run_meta_common,
            "model": "random_forest",
            "encoding": "target",
            "te_cols": ",".join(te_cols),
            **rf_metrics,
        },
    )

    # -----------------------
    # 3) MLP
    # Critical fix:
    # split outer-train into train/val FIRST,
    # then fit target encoder on X_tr only
    # -----------------------
    X_tr_base, X_val_base, y_tr, y_val = train_test_split(
        X_train_base,
        y_train,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )

    encoder_mlp = TargetEncoder(cols=te_cols, smoothing=20.0).fit(X_tr_base, y_tr)

    X_tr_te = encoder_mlp.transform(X_tr_base)
    X_val_te = encoder_mlp.transform(X_val_base)
    X_test_te_mlp = encoder_mlp.transform(X_test_base)

    mlp_prep = build_preprocessor(cat_features=te_cat, num_features=te_num)
    mlp_model, mlp_prep, train_losses, val_losses = train_mlp(
        X_tr_te, y_tr, X_val_te, y_val, preprocessor=mlp_prep
    )
    mlp_pred = predict_mlp(mlp_model, mlp_prep, X_test_te_mlp)
    mlp_metrics = compute_metrics(y_test, mlp_pred)

    mlp_model_path = MODELS_DIR / "mlp.pt"
    torch.save(mlp_model.state_dict(), mlp_model_path)

    mlp_prep_path = MODELS_DIR / "mlp_preprocessor.joblib"
    joblib.dump(mlp_prep, mlp_prep_path)

    mlp_te_path = MODELS_DIR / "target_encoder_mlp.joblib"
    joblib.dump(encoder_mlp, mlp_te_path)

    history_df = pd.DataFrame(
        {
            "epoch": range(1, len(train_losses) + 1),
            "train_loss": train_losses,
            "val_loss": val_losses,
        }
    )
    history_df.to_csv(mlp_history_path, index=False)

    save_metrics_row(
        metrics_path,
        {
            **run_meta_common,
            "model": "mlp",
            "encoding": "target",
            "te_cols": ",".join(te_cols),
            **mlp_metrics,
        },
    )

    # -----------------------
    # Save predictions
    # -----------------------
    pred_df = pd.DataFrame(
        {
            "y_true": y_test,
            "y_pred_ridge": ridge_pred,
            "y_pred_random_forest": rf_pred,
            "y_pred_mlp": mlp_pred,
        }
    )
    pred_df.to_csv(preds_path, index=False)

    print("\n=== Training Complete ===")
    print("Saved models:")
    print(f"  - {_safe_path_display(ridge_path)}")
    print(f"  - {_safe_path_display(rf_path)}")
    print(f"  - {_safe_path_display(mlp_model_path)}")
    print(f"  - {_safe_path_display(mlp_prep_path)}")
    print(f"  - {_safe_path_display(te_path)}")
    print(f"  - {_safe_path_display(mlp_te_path)}")
    print("Saved results:")
    print(f"  - {_safe_path_display(metrics_path)}")
    print(f"  - {_safe_path_display(preds_path)}")
    print(f"  - {_safe_path_display(test_keys_path)}")
    print(f"  - {_safe_path_display(mlp_history_path)}")
    print("\nMetrics (test set):")
    print(f"  Ridge:         {ridge_metrics}")
    print(f"  Random Forest: {rf_metrics}")
    print(f"  MLP:           {mlp_metrics}")
    print("=========================\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        sys.exit(1)
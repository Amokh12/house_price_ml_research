# src/evaluation.py
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from src.config import RESULTS_DIR, FIGURES_DIR, MODELS_DIR, LOG_TARGET


# -----------------------
# Utilities (no path leakage)
# -----------------------
def _safe_path_display(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except Exception:
        return path.name


def _ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _save_fig(filename: str) -> None:
    out = FIGURES_DIR / filename
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


# -----------------------
# Loading
# -----------------------
def load_inputs() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics_path = RESULTS_DIR / "metrics.csv"
    preds_path = RESULTS_DIR / "test_predictions.csv"
    keys_path = RESULTS_DIR / "test_keys.csv"

    if not metrics_path.exists():
        raise FileNotFoundError("metrics.csv not found. Run model training first.")
    if not preds_path.exists():
        raise FileNotFoundError("test_predictions.csv not found. Run model training first.")
    if not keys_path.exists():
        raise FileNotFoundError("test_keys.csv not found. Run model training first.")

    metrics_df = pd.read_csv(metrics_path)
    preds_df = pd.read_csv(preds_path)
    keys_df = pd.read_csv(keys_path)

    if len(preds_df) != len(keys_df):
        raise ValueError("test_predictions.csv and test_keys.csv have different row counts.")

    return metrics_df, preds_df, keys_df


# -----------------------
# Metrics helpers
# -----------------------
def compute_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.clip(np.abs(y_true), 1e-9, None)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))


def median_ape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.clip(np.abs(y_true), 1e-9, None)
    return float(np.median(np.abs((y_true - y_pred) / denom)))


def back_to_price(log_values: np.ndarray) -> np.ndarray:
    return np.expm1(log_values)


# -----------------------
# Plotting
# -----------------------
def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    """
    Uses the last occurrence per model (in case you ran training multiple times).
    """
    last = metrics_df.groupby("model", as_index=False).tail(1).copy()

    order = ["ridge", "random_forest", "mlp"]
    last["model"] = pd.Categorical(last["model"], categories=order, ordered=True)
    last = last.sort_values("model")

    plt.figure(figsize=(6, 4))
    plt.bar(last["model"].astype(str), last["rmse"])
    plt.title("Model Comparison (RMSE)")
    plt.xlabel("Model")
    plt.ylabel("RMSE (target scale)")
    _save_fig("compare_rmse.png")

    plt.figure(figsize=(6, 4))
    plt.bar(last["model"].astype(str), last["mae"])
    plt.title("Model Comparison (MAE)")
    plt.xlabel("Model")
    plt.ylabel("MAE (target scale)")
    _save_fig("compare_mae.png")

    plt.figure(figsize=(6, 4))
    plt.bar(last["model"].astype(str), last["r2"])
    plt.title("Model Comparison (R²)")
    plt.xlabel("Model")
    plt.ylabel("R²")
    _save_fig("compare_r2.png")


def plot_pred_vs_actual(df_eval: pd.DataFrame, model_col: str, title: str, filename: str) -> None:
    y_true = df_eval["y_true"].to_numpy()
    y_pred = df_eval[model_col].to_numpy()

    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(y_true, y_pred, s=8, alpha=0.25)

    mn = float(min(y_true.min(), y_pred.min()))
    mx = float(max(y_true.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx], linewidth=2)

    plt.title(title)
    plt.xlabel("Actual (target scale)")
    plt.ylabel("Predicted (target scale)")
    _save_fig(filename)


def plot_residual_hist(df_eval: pd.DataFrame, model_col: str, title: str, filename: str) -> None:
    resid = df_eval[model_col].to_numpy() - df_eval["y_true"].to_numpy()
    plt.figure(figsize=(6, 4))
    plt.hist(resid, bins=80)
    plt.title(title)
    plt.xlabel("Residual (pred - actual)")
    plt.ylabel("Count")
    _save_fig(filename)


def plot_error_by_group(
    df_eval: pd.DataFrame,
    model_col: str,
    group_col: str,
    top_n: int,
    filename: str,
    title: str,
) -> None:
    d = df_eval.copy()
    d["abs_err"] = np.abs(d[model_col] - d["y_true"])

    counts = d[group_col].value_counts().head(top_n)
    groups = counts.index.tolist()

    mae_by = d[d[group_col].isin(groups)].groupby(group_col)["abs_err"].mean().sort_values(ascending=False)

    plt.figure(figsize=(10, 4.5))
    plt.bar(mae_by.index.astype(str), mae_by.values)
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.xlabel(group_col)
    plt.ylabel("MAE (target scale)")
    _save_fig(filename)


def plot_interaction_heatmap_mae(
    df_eval: pd.DataFrame,
    model_col: str,
    row_col: str,
    col_col: str,
    top_rows: int,
    filename: str,
    title: str,
) -> None:
    d = df_eval.copy()
    d["abs_err"] = np.abs(d[model_col] - d["y_true"])

    top = d[row_col].value_counts().head(top_rows).index
    dd = d[d[row_col].isin(top)]

    pivot = dd.pivot_table(index=row_col, columns=col_col, values="abs_err", aggfunc="mean")
    pivot = pivot.fillna(np.nan)

    plt.figure(figsize=(10, 6))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label="MAE (target scale)")
    plt.yticks(range(len(pivot.index)), pivot.index.astype(str))
    plt.xticks(range(len(pivot.columns)), pivot.columns.astype(str), rotation=45, ha="right")
    plt.title(title)
    plt.xlabel(col_col)
    plt.ylabel(row_col)
    _save_fig(filename)


def plot_mlp_training_curve() -> None:
    """
    Reads results/mlp_training_history.csv and saves figures/mlp_training_curve.png
    """
    history_path = RESULTS_DIR / "mlp_training_history.csv"
    if not history_path.exists():
        return

    history_df = pd.read_csv(history_path)
    required_cols = {"epoch", "train_loss", "val_loss"}
    if not required_cols.issubset(history_df.columns):
        return

    plt.figure(figsize=(7, 4.5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Training Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    plt.title("MLP Training and Validation Loss by Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    _save_fig("mlp_training_curve.png")


# -----------------------
# Feature importance (RF)
# -----------------------
def plot_rf_feature_importance(top_n: int = 20) -> None:
    rf_path = MODELS_DIR / "random_forest.joblib"
    if not rf_path.exists():
        return

    rf_pipe = joblib.load(rf_path)

    if not hasattr(rf_pipe, "named_steps"):
        return
    if "prep" not in rf_pipe.named_steps or "model" not in rf_pipe.named_steps:
        return

    prep = rf_pipe.named_steps["prep"]
    model = rf_pipe.named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        return

    try:
        feat_names = prep.get_feature_names_out()
    except Exception:
        feat_names = np.array([f"f{i}" for i in range(len(model.feature_importances_))])

    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:top_n]

    top_feats = feat_names[order]
    top_imps = importances[order]

    plt.figure(figsize=(10, 5))
    plt.barh(top_feats[::-1], top_imps[::-1])
    plt.title(f"Random Forest Feature Importance (Top {top_n})")
    plt.xlabel("Importance")
    _save_fig("rf_feature_importance_top20.png")


# -----------------------
# Extra: £-scale interpretability (if log target)
# -----------------------
def compute_price_scale_metrics(df_eval: pd.DataFrame) -> pd.DataFrame:
    if not LOG_TARGET:
        return pd.DataFrame()

    out_rows = []
    y_true_price = back_to_price(df_eval["y_true"].to_numpy())

    for col in ["y_pred_ridge", "y_pred_random_forest", "y_pred_mlp"]:
        if col not in df_eval.columns:
            continue
        y_pred_price = back_to_price(df_eval[col].to_numpy())

        mae_gbp = float(np.mean(np.abs(y_true_price - y_pred_price)))
        mape = safe_mape(y_true_price, y_pred_price)
        mdape = median_ape(y_true_price, y_pred_price)

        out_rows.append(
            {
                "model": col.replace("y_pred_", ""),
                "mae_gbp": mae_gbp,
                "mape": mape,
                "mdape": mdape,
            }
        )

    return pd.DataFrame(out_rows)


def main() -> None:
    _ensure_dirs()

    metrics_df, preds_df, keys_df = load_inputs()

    df_eval = pd.concat([keys_df.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)

    plot_model_comparison(metrics_df)

    models = [
        ("y_pred_ridge", "Ridge: Predicted vs Actual", "pred_vs_actual_ridge.png", "Residuals (Ridge)", "residual_hist_ridge.png"),
        ("y_pred_random_forest", "Random Forest: Predicted vs Actual", "pred_vs_actual_random_forest.png", "Residuals (Random Forest)", "residual_hist_random_forest.png"),
        ("y_pred_mlp", "MLP: Predicted vs Actual", "pred_vs_actual_mlp.png", "Residuals (MLP)", "residual_hist_mlp.png"),
    ]

    for pred_col, scat_title, scat_file, resid_title, resid_file in models:
        plot_pred_vs_actual(df_eval, pred_col, scat_title, scat_file)
        plot_residual_hist(df_eval, pred_col, resid_title, resid_file)

    if "district" in df_eval.columns:
        plot_error_by_group(
            df_eval, "y_pred_random_forest", "district", top_n=15,
            filename="rf_mae_by_district_top15.png",
            title="Random Forest: MAE by District (Top 15 by Frequency)"
        )

    if "property_type" in df_eval.columns:
        plot_error_by_group(
            df_eval, "y_pred_random_forest", "property_type", top_n=10,
            filename="rf_mae_by_property_type.png",
            title="Random Forest: MAE by Property Type"
        )

    if "district" in df_eval.columns and "property_type" in df_eval.columns:
        plot_interaction_heatmap_mae(
            df_eval,
            model_col="y_pred_random_forest",
            row_col="district",
            col_col="property_type",
            top_rows=12,
            filename="rf_mae_heatmap_district_x_property_type.png",
            title="Random Forest: Interaction Heatmap (District × Property Type MAE)"
        )

    plot_rf_feature_importance(top_n=20)

    # New: MLP epoch plot
    plot_mlp_training_curve()

    price_metrics = compute_price_scale_metrics(df_eval)
    if not price_metrics.empty:
        out_path = RESULTS_DIR / "price_scale_metrics.csv"
        price_metrics.to_csv(out_path, index=False)

    df_eval.to_csv(RESULTS_DIR / "evaluation_dataset.csv", index=False)

    print("\n=== Evaluation Complete ===")
    print(f"Figures saved to: {_safe_path_display(FIGURES_DIR)}")
    print(f"Results saved to: {_safe_path_display(RESULTS_DIR)}")
    if (RESULTS_DIR / "mlp_training_history.csv").exists():
        print("Also saved: mlp_training_curve.png")
    if LOG_TARGET and not price_metrics.empty:
        print("Also saved: price_scale_metrics.csv")
    print("==========================\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        sys.exit(1)
# src/dashboard.py
# streamlit run src/dashboard.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st


# -------------------------
# Paths
# -------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


# -------------------------
# Helpers
# -------------------------
def safe_name(p: Path) -> str:
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except Exception:
        return p.name


@st.cache_data(show_spinner=False)
def load_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_csv(path)


def show_image_if_exists(
    filename: str,
    caption: str | None = None,
    explanation: str | None = None,
    show_missing_message: bool = False,
) -> bool:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
        if explanation:
            st.caption(explanation)
        return True

    if show_missing_message:
        st.info(f"Missing figure: {safe_name(path)}")
    return False


def section_header(title: str, subtitle: str | None = None) -> None:
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def require_file(path: Path, label: str) -> bool:
    if not path.exists():
        st.error(f"Required file missing: {label} ({safe_name(path)})")
        return False
    return True


def clean_display_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Replace Python None / NaN / empty strings with em dash for display
    out = out.where(pd.notna(out), "—")
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].replace(
                {
                    "None": "—",
                    "nan": "—",
                    "NaN": "—",
                    "": "—",
                }
            )
    return out


def latest_metrics_table(metrics_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if metrics_df is None or metrics_df.empty:
        return None

    last = metrics_df.groupby("model", as_index=False).tail(1).copy()
    cols = [c for c in ["model", "rmse", "mae", "r2", "encoding", "te_cols"] if c in last.columns]
    last = last[cols].sort_values("model").reset_index(drop=True)

    for col in ["rmse", "mae", "r2"]:
        if col in last.columns:
            last[col] = pd.to_numeric(last[col], errors="coerce").round(4)

    return clean_display_df(last)


def show_existing_eda_images(image_specs: list[tuple[str, str, str]]) -> None:
    shown_any = False
    for filename, caption, explanation in image_specs:
        shown = show_image_if_exists(
            filename,
            caption=caption,
            explanation=explanation,
            show_missing_message=False,
        )
        shown_any = shown_any or shown

    if not shown_any:
        st.warning("No EDA figures were found in the figures folder.")


# -------------------------
# App
# -------------------------
def main() -> None:
    st.set_page_config(
        page_title="House Price ML Research Dashboard",
        layout="wide",
    )

    st.title("House Price ML Research Dashboard")
    st.caption("MSc Data Science Project • Model comparison, diagnostics, and interaction analysis")

    page = st.sidebar.radio(
        "Navigate",
        [
            "Overview",
            "EDA Snapshot",
            "Model Results",
            "Error & Interaction Analysis",
            "Conclusion & Future Work",
        ],
        index=0,
    )

    metrics_df = load_csv(RESULTS_DIR / "metrics.csv")
    preds_df = load_csv(RESULTS_DIR / "test_predictions.csv")
    keys_df = load_csv(RESULTS_DIR / "test_keys.csv")
    eval_df = load_csv(RESULTS_DIR / "evaluation_dataset.csv")
    price_scale_df = load_csv(RESULTS_DIR / "price_scale_metrics.csv")

    # OVERVIEW
    if page == "Overview":
        section_header("Project summary")
        st.markdown(
            """
This dashboard summarizes the modelling pipeline:
- Preprocessing and feature engineering on UK Land Registry Price Paid Data (London scope)
- Model comparison across:
  - Ridge Regression (linear baseline)
  - Random Forest (non-linear ensemble)
  - Custom MLP (neural network)
- Evaluation includes accuracy metrics, residual diagnostics, and interaction analysis (district × property type)
"""
        )

        col1, col2 = st.columns([1, 1])

        with col1:
            section_header("Artefact status")
            st.write(
                {
                    "results/metrics.csv": (RESULTS_DIR / "metrics.csv").exists(),
                    "results/test_predictions.csv": (RESULTS_DIR / "test_predictions.csv").exists(),
                    "results/test_keys.csv": (RESULTS_DIR / "test_keys.csv").exists(),
                    "results/evaluation_dataset.csv": (RESULTS_DIR / "evaluation_dataset.csv").exists(),
                    "results/price_scale_metrics.csv": (RESULTS_DIR / "price_scale_metrics.csv").exists(),
                    "figures/": FIGURES_DIR.exists(),
                }
            )

        with col2:
            section_header("Latest model metrics (from metrics.csv)")
            latest_metrics = latest_metrics_table(metrics_df)
            if latest_metrics is None:
                st.warning("metrics.csv not found or empty. Run training first.")
            else:
                st.dataframe(latest_metrics, width="stretch", hide_index=True)
                st.caption("Lower RMSE and MAE are better. Higher R² is better.")

        st.divider()
        section_header("Key plots (quick view)")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_image_if_exists(
                "compare_rmse.png",
                "RMSE comparison",
                "RMSE measures the typical size of prediction errors. Lower values indicate better predictive accuracy.",
            )
        with c2:
            show_image_if_exists(
                "compare_mae.png",
                "MAE comparison",
                "MAE gives the average absolute prediction error and is less sensitive to large outliers than RMSE.",
            )
        with c3:
            show_image_if_exists(
                "compare_r2.png",
                "R² comparison",
                "R² measures explained variance. Values closer to 1 indicate stronger predictive fit.",
            )

    # EDA SNAPSHOT
    elif page == "EDA Snapshot":
        section_header("EDA snapshot", "Selected exploratory plots saved in the figures folder.")
        st.markdown(
            """
These plots summarize the target distribution, key categorical patterns, and broad spatial/temporal variation in prices.
Only figures that currently exist are shown below.
"""
        )

        col1, col2 = st.columns(2)

        with col1:
            show_existing_eda_images(
                [
                    (
                        "price_distribution.png",
                        "Price distribution",
                        "This plot shows the raw sale-price distribution, which is typically right-skewed in housing data.",
                    ),
                    (
                        "log_price_distribution.png",
                        "Log(price) distribution",
                        "The log transform usually makes the target more symmetric and easier for models to learn.",
                    ),
                    (
                        "property_type_counts.png",
                        "Property type counts",
                        "This plot shows how observations are distributed across property categories.",
                    ),
                    (
                        "monthly_trend.png",
                        "Median price by month",
                        "This figure highlights any broad month-to-month trend in the 2025 transaction data.",
                    ),
                ]
            )

        with col2:
            show_existing_eda_images(
                [
                    (
                        "district_price_ranking_top20.png",
                        "Top districts by median price",
                        "This plot compares median prices across the highest-priced districts.",
                    ),
                    (
                        "price_by_property_type.png",
                        "Price by property type (boxplot)",
                        "This figure compares the distribution of prices across property types and highlights spread and outliers.",
                    ),
                    (
                        "price_by_district_top10.png",
                        "Price by district (top 10 by count)",
                        "This plot focuses on the most common districts to compare typical price levels.",
                    ),
                    # Intentionally removed:
                    # postcode_district_price_variation.png
                    # because it is missing and should not show a placeholder message
                ]
            )

    # MODEL RESULTS
    elif page == "Model Results":
        section_header("Model results", "Metrics and diagnostic plots from the test set.")

        if not require_file(RESULTS_DIR / "metrics.csv", "metrics.csv"):
            st.stop()
        if not require_file(RESULTS_DIR / "test_predictions.csv", "test_predictions.csv"):
            st.stop()

        st.subheader("Metrics table (latest run)")
        latest_metrics = latest_metrics_table(metrics_df)
        if latest_metrics is not None:
            st.dataframe(latest_metrics, width="stretch", hide_index=True)
            st.caption("The table shows the most recent row per model from metrics.csv.")
        else:
            st.warning("No metrics rows found.")

        st.subheader("£-scale interpretability metrics (if using log target)")
        if price_scale_df is not None and not price_scale_df.empty:
            st.dataframe(clean_display_df(price_scale_df), width="stretch", hide_index=True)
            st.caption("These metrics convert performance back into price-scale interpretation where available.")
        else:
            st.info("price_scale_metrics.csv not found. If LOG_TARGET=True, re-run evaluation.")

        st.divider()
        st.subheader("Comparison plots")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_image_if_exists(
                "compare_rmse.png",
                "RMSE",
                "Lower RMSE indicates smaller typical prediction errors, with extra penalty for large misses.",
            )
        with c2:
            show_image_if_exists(
                "compare_mae.png",
                "MAE",
                "Lower MAE indicates lower average absolute error and is easier to interpret directly.",
            )
        with c3:
            show_image_if_exists(
                "compare_r2.png",
                "R²",
                "Higher R² indicates that the model explains a larger share of variation in house prices.",
            )

        st.divider()
        st.subheader("Predicted vs Actual")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_image_if_exists(
                "pred_vs_actual_ridge.png",
                "Ridge",
                "Points closer to the diagonal indicate more accurate predictions.",
            )
        with c2:
            show_image_if_exists(
                "pred_vs_actual_random_forest.png",
                "Random Forest",
                "A tighter cloud around the diagonal suggests stronger fit on the test set.",
            )
        with c3:
            show_image_if_exists(
                "pred_vs_actual_mlp.png",
                "MLP",
                "This plot shows whether the neural network predictions track actual values consistently.",
            )

        st.subheader("Residual distributions")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_image_if_exists(
                "residual_hist_ridge.png",
                "Ridge residuals",
                "Residuals centered near zero suggest low systematic bias.",
            )
        with c2:
            show_image_if_exists(
                "residual_hist_random_forest.png",
                "Random Forest residuals",
                "A narrower residual spread usually indicates better error control.",
            )
        with c3:
            show_image_if_exists(
                "residual_hist_mlp.png",
                "MLP residuals",
                "This helps assess whether MLP errors are biased or more dispersed.",
            )

        st.divider()
        st.subheader("Neural network training behaviour")
        show_image_if_exists(
            "mlp_training_curve.png",
            "MLP training and validation loss by epoch",
            "This curve is used to assess convergence and overfitting. Closely aligned losses suggest stable generalization.",
        )

        st.divider()
        st.subheader("Random Forest interpretability")
        show_image_if_exists(
            "rf_feature_importance_top20.png",
            "Random Forest: Top 20 feature importances",
            "This plot highlights which engineered features contribute most to predictive performance in the Random Forest model.",
        )

    # ERROR & INTERACTION ANALYSIS
    elif page == "Error & Interaction Analysis":
        section_header(
            "Error & interaction analysis",
            "Filter test-set results and inspect errors across district/property type.",
        )

        if eval_df is None or eval_df.empty:
            if preds_df is None or keys_df is None:
                st.error("evaluation_dataset.csv missing and could not be reconstructed from keys/predictions.")
                st.stop()
            eval_df = pd.concat([keys_df.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)

        model_col = st.selectbox(
            "Select model prediction column",
            ["y_pred_ridge", "y_pred_random_forest", "y_pred_mlp"],
            index=1,
        )

        df = eval_df.copy()
        df["residual"] = df[model_col] - df["y_true"]
        df["abs_error"] = df["residual"].abs()

        fcols = st.columns(4)
        district_vals = sorted([x for x in df["district"].dropna().unique()]) if "district" in df.columns else []
        ptype_vals = sorted([x for x in df["property_type"].dropna().unique()]) if "property_type" in df.columns else []
        tenure_vals = sorted([x for x in df["tenure"].dropna().unique()]) if "tenure" in df.columns else []

        with fcols[0]:
            district_sel = st.multiselect("District", district_vals, default=[])
        with fcols[1]:
            ptype_sel = st.multiselect("Property Type", ptype_vals, default=[])
        with fcols[2]:
            tenure_sel = st.multiselect("Tenure", tenure_vals, default=[])
        with fcols[3]:
            max_rows = st.number_input("Max rows to display", min_value=50, max_value=5000, value=500, step=50)

        if district_sel and "district" in df.columns:
            df = df[df["district"].isin(district_sel)]
        if ptype_sel and "property_type" in df.columns:
            df = df[df["property_type"].isin(ptype_sel)]
        if tenure_sel and "tenure" in df.columns:
            df = df[df["tenure"].isin(tenure_sel)]

        st.subheader("Filtered summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Mean abs error", f"{df['abs_error'].mean():.3f}" if len(df) else "—")
        c3.metric("Median abs error", f"{df['abs_error'].median():.3f}" if len(df) else "—")
        c4.metric("Mean residual", f"{df['residual'].mean():.3f}" if len(df) else "—")
        st.caption("Residual = prediction minus true value. Positive residuals indicate overprediction.")

        st.divider()
        st.subheader("Precomputed interaction heatmap (Random Forest)")
        show_image_if_exists(
            "rf_mae_heatmap_district_x_property_type.png",
            "District × Property Type MAE (Random Forest)",
            "This heatmap highlights where prediction errors vary jointly by district and property type.",
        )

        st.divider()
        st.subheader("Group-level error tables")

        if "district" in df.columns:
            top_d = (
                df.groupby("district")["abs_error"]
                .agg(["mean", "median", "count"])
                .reset_index()
                .sort_values("mean", ascending=False)
            )
            st.markdown("**MAE by district (filtered)**")
            st.dataframe(clean_display_df(top_d.head(20)), width="stretch", hide_index=True)

        if "property_type" in df.columns:
            top_p = (
                df.groupby("property_type")["abs_error"]
                .agg(["mean", "median", "count"])
                .reset_index()
                .sort_values("mean", ascending=False)
            )
            st.markdown("**MAE by property type (filtered)**")
            st.dataframe(clean_display_df(top_p), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Sample predictions")
        cols_to_show = [
            c for c in
            ["district", "property_type", "tenure", "postcode_district", "postcode_area", "y_true", model_col, "residual", "abs_error"]
            if c in df.columns
        ]
        st.dataframe(clean_display_df(df[cols_to_show].head(int(max_rows))), width="stretch", hide_index=True)

    # CONCLUSION
    else:
        section_header("Conclusion & future work")

        st.markdown(
            """
### Where the research stands
- Data cleaning, feature engineering, modelling, evaluation, and interaction analysis are complete.
- Results are coherent and consistent with common tabular machine learning behaviour.

### Key takeaways
- Location-related variables are strong predictors of house prices.
- Prediction errors vary across district and property type combinations.
- Classical models can match or outperform a simple neural network on structured tabular data.
- The neural network training curve was monitored to assess convergence and overfitting.

### Limitations
- The feature set is relatively limited and does not include richer property or neighbourhood attributes.
- Full spatial granularity is constrained by the available source data.
- Split design can affect reported performance, especially where temporal drift matters.

### Future work
- Add richer property attributes and spatial features.
- Extend time-aware validation.
- Compare against stronger tabular learners such as gradient boosting.
"""
        )

        st.divider()
        st.subheader("Download key artefacts")
        artefacts = [
            RESULTS_DIR / "metrics.csv",
            RESULTS_DIR / "test_predictions.csv",
            RESULTS_DIR / "test_keys.csv",
            RESULTS_DIR / "evaluation_dataset.csv",
            RESULTS_DIR / "price_scale_metrics.csv",
        ]
        for p in artefacts:
            if p.exists():
                st.download_button(
                    label=f"Download {p.name}",
                    data=p.read_bytes(),
                    file_name=p.name,
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
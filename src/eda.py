# src/eda.py
from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from src.config import FEATURE_DATA_PARQUET, FIGURES_DIR, RESULTS_DIR, LOG_TARGET_COL


def _safe_path_display(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except Exception:
        return path.name


def load_data() -> pd.DataFrame:
    if not FEATURE_DATA_PARQUET.exists():
        raise FileNotFoundError(
            "Feature dataset not found. Run:\n"
            "python -m src.feature_engineering"
        )
    return pd.read_parquet(FEATURE_DATA_PARQUET)


def save_fig(name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_table(df: pd.DataFrame, name: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / name, index=True)


# -----------------------------
# BASIC DATASET SUMMARY
# -----------------------------
def dataset_summary(df: pd.DataFrame):
    summary = pd.DataFrame({
        "rows": [len(df)],
        "columns": [len(df.columns)],
        "min_price": [df["price"].min()],
        "median_price": [df["price"].median()],
        "max_price": [df["price"].max()],
    })
    save_table(summary, "dataset_summary.csv")


# -----------------------------
# PRICE DISTRIBUTIONS
# -----------------------------
def plot_price_distribution(df):
    plt.figure(figsize=(7,5))
    plt.hist(df["price"], bins=100)
    plt.title("House Price Distribution")
    plt.xlabel("Price (£)")
    plt.ylabel("Count")
    save_fig("price_distribution.png")


def plot_log_distribution(df):
    if LOG_TARGET_COL not in df.columns:
        return
    plt.figure(figsize=(7,5))
    plt.hist(df[LOG_TARGET_COL], bins=100)
    plt.title("Log(Price) Distribution")
    plt.xlabel("log(price)")
    plt.ylabel("Count")
    save_fig("log_price_distribution.png")


# -----------------------------
# PROPERTY TYPE
# -----------------------------
def property_type_counts(df):
    counts = df["property_type"].value_counts().sort_index()
    plt.figure(figsize=(6,4))
    plt.bar(counts.index, counts.values)
    plt.title("Property Type Distribution")
    plt.xlabel("Property Type")
    plt.ylabel("Count")
    save_fig("property_type_counts.png")

    save_table(counts.rename("count"), "property_type_counts.csv")


def price_by_property_type(df):
    grouped = list(df.groupby("property_type"))
    labels = [k for k,_ in grouped]
    data = [g["price"].values for _,g in grouped]

    plt.figure(figsize=(7,5))
    plt.boxplot(data, tick_labels=labels, showfliers=False)
    plt.title("Price by Property Type")
    plt.ylabel("Price (£)")
    save_fig("price_by_property_type.png")


def log_price_by_property_type(df):
    if LOG_TARGET_COL not in df.columns:
        return

    grouped = list(df.groupby("property_type"))
    labels = [k for k,_ in grouped]
    data = [g[LOG_TARGET_COL].values for _,g in grouped]

    plt.figure(figsize=(7,5))
    plt.boxplot(data, tick_labels=labels, showfliers=False)
    plt.title("Log(Price) by Property Type")
    plt.ylabel("log(price)")
    save_fig("log_price_by_property_type.png")


# -----------------------------
# DISTRICT ANALYSIS
# -----------------------------
def district_ranking(df):
    med = df.groupby("district")["price"].median().sort_values(ascending=False).head(20)

    plt.figure(figsize=(8,10))
    plt.barh(med.index[::-1], med.values[::-1])
    plt.title("Top 20 Districts by Median Price")
    plt.xlabel("Median Price (£)")
    save_fig("district_price_ranking_top20.png")

    save_table(med.rename("median_price"), "district_median_prices.csv")


def price_by_district(df):
    top = df["district"].value_counts().head(10).index
    subset = df[df["district"].isin(top)]

    med = subset.groupby("district")["price"].median().sort_values()
    order = med.index.tolist()

    data = [subset[subset["district"] == d]["price"] for d in order]

    plt.figure(figsize=(10,6))
    plt.boxplot(data, tick_labels=order, showfliers=False)
    plt.xticks(rotation=45)
    plt.title("Price by District (Top 10 by Count)")
    plt.ylabel("Price (£)")
    save_fig("price_by_district_top10.png")


# -----------------------------
# POSTCODE EFFECTS
# -----------------------------
def postcode_effects(df):
    top = df["postcode_district"].value_counts().head(10).index
    subset = df[df["postcode_district"].isin(top)]

    med = subset.groupby("postcode_district")["price"].median().sort_values()
    order = med.index.tolist()

    data = [subset[subset["postcode_district"] == p]["price"] for p in order]

    plt.figure(figsize=(10,6))
    plt.boxplot(data, tick_labels=order, showfliers=False)
    plt.xticks(rotation=45)
    plt.title("Price Variation by Postcode District")
    plt.ylabel("Price (£)")
    save_fig("postcode_price_variation.png")


# -----------------------------
# TEMPORAL TREND
# -----------------------------
def monthly_trend(df):
    monthly = df.groupby("month")["price"].median().reset_index()

    plt.figure(figsize=(7,5))
    plt.plot(monthly["month"], monthly["price"], marker="o")
    plt.title("Median Price by Month")
    plt.xlabel("Month")
    plt.ylabel("Median Price (£)")
    save_fig("monthly_trend.png")

    save_table(monthly, "monthly_median_prices.csv")


# -----------------------------
# INTERACTION EFFECT
# -----------------------------
def district_property_interaction(df):
    top = df["district"].value_counts().head(6).index
    subset = df[df["district"].isin(top)]

    pivot = (
        subset.groupby(["district","property_type"])["price"]
        .median()
        .reset_index()
        .pivot(index="district", columns="property_type", values="price")
    )

    plt.figure(figsize=(9,6))
    for col in pivot.columns:
        plt.plot(pivot.index, pivot[col], marker="o", label=col)

    plt.xticks(rotation=45)
    plt.title("District × Property Type Interaction")
    plt.ylabel("Median Price (£)")
    plt.legend(title="Property Type")
    save_fig("district_property_interaction.png")


# -----------------------------
# CORRELATION HEATMAP
# -----------------------------
def correlation_heatmap(df):
    numeric = df.select_dtypes(include=np.number)

    corr = numeric.corr()

    plt.figure(figsize=(6,5))
    plt.imshow(corr, interpolation="nearest")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation Heatmap")
    save_fig("correlation_heatmap.png")

    save_table(corr, "correlation_matrix.csv")


# -----------------------------
# MAIN
# -----------------------------
def main():

    df = load_data()

    print("\nEDA running...")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    dataset_summary(df)

    plot_price_distribution(df)
    plot_log_distribution(df)

    property_type_counts(df)
    price_by_property_type(df)
    log_price_by_property_type(df)

    district_ranking(df)
    price_by_district(df)

    postcode_effects(df)

    monthly_trend(df)

    district_property_interaction(df)

    correlation_heatmap(df)

    print(f"\nFigures saved to: {_safe_path_display(FIGURES_DIR)}")
    print(f"Tables saved to: {_safe_path_display(RESULTS_DIR)}")


if __name__ == "__main__":
    main()
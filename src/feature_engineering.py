# src/feature_engineering.py
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_DATA_CSV,
    FEATURE_DATA_PARQUET,
    TARGET_COL,
    LOG_TARGET,
    LOG_TARGET_COL,
    POSTCODE_REDUCED_COL,
    USE_FULL_POSTCODE,
)

POSTCODE_DISTRICT_REGEX = re.compile(r"^([A-Z]{1,2}\d[A-Z\d]?)\s*\d[A-Z]{2}$")
POSTCODE_AREA_REGEX = re.compile(r"^([A-Z]{1,2})\d")


def _safe_path_display(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except Exception:
        return path.name


def load_clean_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            "Clean dataset not found. Please run preprocessing first:\n"
            "  python -m src.data_preprocessing"
        )
    return pd.read_csv(path, low_memory=False)


def extract_postcode_district(postcode: Optional[str]) -> Optional[str]:
    if postcode is None or (isinstance(postcode, float) and pd.isna(postcode)):
        return None

    s = str(postcode).strip().upper()
    if not s:
        return None

    s = " ".join(s.split())

    m = POSTCODE_DISTRICT_REGEX.match(s)
    if m:
        return m.group(1)

    parts = s.split(" ")
    return parts[0] if parts else None


def extract_postcode_area(postcode_district: Optional[str]) -> Optional[str]:
    if postcode_district is None or (isinstance(postcode_district, float) and pd.isna(postcode_district)):
        return None

    s = str(postcode_district).strip().upper()
    if not s:
        return None

    m = POSTCODE_AREA_REGEX.match(s)
    return m.group(1) if m else None


def enforce_basic_types(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["property_type", "new_build", "tenure", "district", "county", "town_city"]:
        if col in df.columns:
            df[col] = df[col].where(df[col].notna(), np.nan)
            df[col] = df[col].astype("string").str.strip().str.upper()
            df[col] = df[col].replace({"": np.nan})
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["date_of_transfer"] = pd.to_datetime(df["date_of_transfer"], errors="coerce")
    df = df[df["date_of_transfer"].notna()].copy()

    df["year"] = df["date_of_transfer"].dt.year
    df["month"] = df["date_of_transfer"].dt.month

    df = df[df["year"].notna() & df["month"].notna()].copy()
    df["year"] = df["year"].astype("int16")
    df["month"] = df["month"].astype("int8")

    month = df["month"].astype(float)
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0).astype("float32")
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0).astype("float32")

    return df


def add_location_features(df: pd.DataFrame) -> pd.DataFrame:
    df[POSTCODE_REDUCED_COL] = df["postcode"].apply(extract_postcode_district)
    df["postcode_area"] = df[POSTCODE_REDUCED_COL].apply(extract_postcode_area)

    if not USE_FULL_POSTCODE and "postcode" in df.columns:
        df = df.drop(columns=["postcode"])

    return df


def add_target_transforms(df: pd.DataFrame) -> pd.DataFrame:
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df[df[TARGET_COL].notna()].copy()

    if LOG_TARGET:
        df[LOG_TARGET_COL] = np.log1p(df[TARGET_COL].astype(float)).astype("float32")

    return df


def run_feature_engineering() -> Tuple[pd.DataFrame, Path]:
    df = load_clean_data(CLEAN_DATA_CSV)

    df = enforce_basic_types(df)
    df = add_time_features(df)
    df = add_location_features(df)
    df = add_target_transforms(df)

    # Keep only rows with essential base features present.
    # Frequency/count features are intentionally NOT created here because they
    # must be fit on the training split only inside the modelling pipeline.
    essential_cols = [
        "district",
        "county",
        "property_type",
        "new_build",
        "tenure",
        "year",
        "month",
        "postcode_area",
    ]
    if POSTCODE_REDUCED_COL in df.columns:
        essential_cols.append(POSTCODE_REDUCED_COL)

    df = df.dropna(subset=essential_cols).copy()

    FEATURE_DATA_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURE_DATA_PARQUET, index=False)

    return df, FEATURE_DATA_PARQUET


def _print_summary(df: pd.DataFrame) -> None:
    print("\n=== Feature Engineering Summary ===")
    print(f"Rows: {len(df):,}")
    preview = [
        c for c in df.columns
        if c in [
            "price", LOG_TARGET_COL,
            "year", "month", "month_sin", "month_cos",
            "district", "county",
            POSTCODE_REDUCED_COL, "postcode_area",
        ]
    ]
    print(f"Key columns present: {preview}")
    if POSTCODE_REDUCED_COL in df.columns:
        print(f"Unique {POSTCODE_REDUCED_COL}: {df[POSTCODE_REDUCED_COL].nunique():,}")
    if "postcode_area" in df.columns:
        print(f"Unique postcode_area: {df['postcode_area'].nunique():,}")
    print("Count/frequency features are not created here; they should be fit on train only.")
    print("==================================\n")


if __name__ == "__main__":
    try:
        df_feat, out = run_feature_engineering()
        _print_summary(df_feat)
        print(f"Feature dataset saved: {_safe_path_display(out)}")
    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        sys.exit(1)
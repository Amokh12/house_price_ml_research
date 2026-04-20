# src/data_preprocessing.py
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from src.config import (
    RAW_PRICE_PAID_CSV,
    CLEAN_DATA_CSV,
    PPD_COLUMNS,
    DROP_COLUMNS,
    DATA_FILTER,
)


def _safe_path_display(path: Path) -> str:
    """
    Return a path relative to the current working directory if possible;
    otherwise return only the filename. This avoids leaking absolute local paths.
    """
    try:
        return str(path.relative_to(Path.cwd()))
    except Exception:
        return path.name


def _resolve_input_path() -> Path:
    """
    Resolves the raw CSV path.

    Expected location (per config):
      data/raw/pp-2025.csv

    If the file is not found, we raise an error without printing any absolute paths.
    """
    if RAW_PRICE_PAID_CSV.exists():
        return RAW_PRICE_PAID_CSV

    # Avoid printing absolute paths. Provide a generic instruction instead.
    raise FileNotFoundError(
        "Raw Price Paid CSV not found at the configured location. "
        "Please place your Price Paid CSV inside data/raw/ (e.g. data/raw/pp-2025.csv) "
        "or update RAW_PRICE_PAID_CSV in src/config.py."
    )


def load_raw_price_paid(csv_path: Path) -> pd.DataFrame:
    """
    HM Land Registry Price Paid Data CSV typically has no header row.
    We assign the official column schema in config.PPD_COLUMNS.
    """
    df = pd.read_csv(
        csv_path,
        header=None,
        names=PPD_COLUMNS,
        dtype=str,  # ingest as str; cast explicitly later (more robust)
        na_values=["", " ", "NULL", "NaN"],
        keep_default_na=True,
        low_memory=False,
    )
    return df


def normalise_postcode(postcode: Optional[str]) -> Optional[str]:
    """
    Normalise UK postcode formatting: uppercase + single space.
    Leaves missing as None.
    """
    if postcode is None or (isinstance(postcode, float) and pd.isna(postcode)):
        return None
    s = str(postcode).strip().upper()
    if not s:
        return None
    # collapse internal whitespace
    return " ".join(s.split())


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply dataset filters from config.DATA_FILTER.
    """
    cfg = DATA_FILTER

    # Normalise key categorical fields
    for col in ["ppd_category", "record_status", "county", "district", "town_city"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()

    # Standard filters
    if cfg.ppd_category:
        df = df[df["ppd_category"] == cfg.ppd_category.upper()]
    if cfg.record_status:
        df = df[df["record_status"] == cfg.record_status.upper()]

    # Geography filters (apply only if set)
    if cfg.county:
        df = df[df["county"] == cfg.county.upper()]
    if cfg.district:
        df = df[df["district"] == cfg.district.upper()]
    if cfg.town_city:
        df = df[df["town_city"] == cfg.town_city.upper()]

    # Price bounds (cast safely first)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[df["price"].notna()]
    df = df[(df["price"] >= cfg.min_price) & (df["price"] <= cfg.max_price)]

    # Dates
    df["date_of_transfer"] = pd.to_datetime(df["date_of_transfer"], errors="coerce", utc=False)
    df = df[df["date_of_transfer"].notna()]

    if cfg.date_min:
        df = df[df["date_of_transfer"] >= pd.to_datetime(cfg.date_min)]
    if cfg.date_max:
        df = df[df["date_of_transfer"] <= pd.to_datetime(cfg.date_max)]

    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Light cleaning:
    - normalise postcode
    - drop obvious non-predictive columns (config.DROP_COLUMNS)
    - standardise categorical codes
    """
    df["postcode"] = df["postcode"].apply(normalise_postcode)

    for col in ["property_type", "new_build", "tenure", "ppd_category", "record_status"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()

    existing_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=existing_drop)

    return df


def save_clean(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def run_preprocessing() -> Tuple[pd.DataFrame, Path]:
    in_path = _resolve_input_path()
    df = load_raw_price_paid(in_path)

    df = apply_filters(df)
    df = basic_cleaning(df)

    # Final type sanity
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["date_of_transfer"] = pd.to_datetime(df["date_of_transfer"], errors="coerce")
    df = df[df["price"].notna() & df["date_of_transfer"].notna()]

    save_clean(df, CLEAN_DATA_CSV)
    return df, CLEAN_DATA_CSV


def _print_summary(df: pd.DataFrame) -> None:
    cfg = asdict(DATA_FILTER)
    print("\n=== Preprocessing Summary ===")
    print(f"Rows: {len(df):,}")
    if len(df) > 0:
        print(f"Date range: {df['date_of_transfer'].min().date()} -> {df['date_of_transfer'].max().date()}")
        print(f"Price range: {df['price'].min():,.0f} -> {df['price'].max():,.0f}")
        if "district" in df.columns:
            top = df["district"].value_counts(dropna=False).head(10)
            print("\nTop districts (first 10):")
            print(top.to_string())
    print("\nApplied filters:")
    for k, v in cfg.items():
        print(f"  - {k}: {v}")
    print("=============================\n")


if __name__ == "__main__":
    try:
        df_clean, out = run_preprocessing()
        _print_summary(df_clean)
        print(f"Clean dataset saved: {_safe_path_display(out)}")
    except Exception as e:
        # Avoid printing any file paths; just print the error message.
        print(f"ERROR: {str(e)}", file=sys.stderr)
        sys.exit(1)
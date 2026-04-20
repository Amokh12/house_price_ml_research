# src/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

# -------------------------
# Project paths
# -------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

for _p in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

# -------------------------
# Raw dataset files
# -------------------------
RAW_PRICE_PAID_CSV = RAW_DIR / "pp-2025.csv"

# Output artifacts
CLEAN_DATA_CSV = PROCESSED_DIR / "pp_clean.csv"
FEATURE_DATA_PARQUET = PROCESSED_DIR / "pp_features.parquet"

# -------------------------
# Column schema (Price Paid Data)
# -------------------------
PPD_COLUMNS: List[str] = [
    "transaction_id",
    "price",
    "date_of_transfer",
    "postcode",
    "property_type",
    "new_build",
    "tenure",
    "paon",
    "saon",
    "street",
    "locality",
    "town_city",
    "district",
    "county",
    "ppd_category",
    "record_status",
]

# Columns to drop early (IDs / high-cardinality address fields / weak predictors)
DROP_COLUMNS: List[str] = [
    "transaction_id",
    "paon",
    "saon",
    "street",
    "locality",
]

# -------------------------
# Dataset filtering (keep scope controlled)
# -------------------------
@dataclass(frozen=True)
class DataFilterConfig:
    # Keep only standard residential sales and active records
    ppd_category: str = "A"
    record_status: str = "A"

    # Geographic scope
    county: Optional[str] = "GREATER LONDON"
    district: Optional[str] = None
    town_city: Optional[str] = None

    # Date range (inclusive bounds)
    date_min: Optional[str] = "2025-01-01"
    date_max: Optional[str] = "2025-12-31"

    # Optional outlier trimming
    min_price: int = 10000
    max_price: int = 5000000


DATA_FILTER = DataFilterConfig()

# -------------------------
# Feature engineering
# -------------------------
TARGET_COL: str = "price"
LOG_TARGET: bool = True
LOG_TARGET_COL: str = "log_price"

# Keep postcode in reduced form to avoid full postcode sparsity
POSTCODE_REDUCED_COL: str = "postcode_district"
USE_FULL_POSTCODE: bool = False

# Base feature lists after feature_engineering.py
# Important:
# - feature_engineering.py now creates only row-wise/base features
# - count/frequency features must be created later inside the modelling pipeline
#   using training data only
CATEGORICAL_FEATURES: List[str] = [
    "property_type",
    "new_build",
    "tenure",
    "district",
    "county",
    POSTCODE_REDUCED_COL,
    "postcode_area",
    "year",
    "month",
]

NUMERIC_FEATURES: List[str] = [
    "month_sin",
    "month_cos",
]

# Count/frequency features to be fit on training data only inside model_training.py
TRAIN_ONLY_COUNT_FEATURES: List[str] = [
    "district_txn_count",
    "postcode_district_txn_count",
    "postcode_area_txn_count",
]

DATE_FEATURES: Tuple[str, ...] = ("year", "month")

# Encoding strategy
CATEGORICAL_ENCODING: str = "onehot"

# Scaling strategy for numeric features
SCALE_NUMERIC: bool = True
SCALER_TYPE: str = "standard"

# -------------------------
# Train/test split and reproducibility
# -------------------------
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2

# Optional time-aware split
TIME_AWARE_SPLIT: bool = True
TIME_SPLIT_CUTOFF = "2025-10-01"
# TIME_AWARE_SPLIT: bool = False
# TIME_SPLIT_CUTOFF: Optional[str] = None



# -------------------------
# Models to compare
# -------------------------
MODEL_LIST: List[str] = [
    "ridge",
    "random_forest",
    "mlp",
]

RIDGE_PARAMS: Dict[str, Any] = {
    "alpha": 1.0,
    "random_state": RANDOM_SEED,
}

RF_PARAMS: Dict[str, Any] = {
    "n_estimators": 400,
    "max_depth": None,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
}

MLP_PARAMS: Dict[str, Any] = {
    "hidden_layers": [256, 128, 64],
    "dropout": 0.1,
    "activation": "relu",
    "batch_size": 512,
    "epochs": 60,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "early_stopping_patience": 8,
}

# -------------------------
# Metrics and reporting
# -------------------------
METRICS: List[str] = ["rmse", "mae", "r2"]
SAVE_PREDICTIONS: bool = True
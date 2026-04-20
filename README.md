# House Price ML Research
### A Comparative Study of Machine Learning Models for House Price Prediction Using Structured Tabular Data

**MSc Data Science | University of Hertfordshire | 7PAM2002-0206-2025**  
**Student:** Amokh Peddi (24084671)  
**Supervisor:** Dr. Carolyn Devereux

---

## Project Overview

This project investigates how different machine learning model architectures perform on the task of residential property price prediction using structured tabular data. Three models are implemented and compared under identical experimental conditions:

- **Ridge Regression** — regularised linear baseline (hedonic pricing analogue)
- **Random Forest** — non-linear tree-based ensemble
- **Custom MLP Neural Network** — feedforward deep learning model (PyTorch)

The dataset used is the **HM Land Registry Price Paid Data (2025)**, filtered to **Greater London** standard residential transactions. The project covers the full data science pipeline: preprocessing, feature engineering, exploratory data analysis, model training, evaluation, and an interactive Streamlit dashboard.

---

## Dataset

**Source:** HM Land Registry Price Paid Data  
**Download:** https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads  
**File used:** `pp-2025.csv` (2025 England & Wales transactions)  
**Scope after filtering:** 54,898 Greater London standard residential sales (Jan–Nov 2025)

> The raw CSV is **not tracked in this repository**. Download `pp-2025.csv` from the link above and place it at `data/raw/pp-2025.csv` before running the pipeline.

---

## Repository Structure

```
house_price_ml_research/
│
├── data/
│   ├── raw/
│   │   └── pp-2025.csv                  ← place downloaded dataset here (not tracked)
│   └── processed/
│       ├── pp_clean.csv                 ← output of preprocessing
│       └── pp_features.parquet          ← output of feature engineering
│
├── figures/                             ← all generated EDA and evaluation plots
│
├── models/                              ← serialised model files
│   ├── ridge.joblib
│   ├── random_forest.joblib
│   ├── target_encoder.joblib
│   ├── mlp.pt
│   ├── mlp_preprocessor.joblib
│   └── target_encoder_mlp.joblib
│
├── results/                             ← CSV artefacts from training and evaluation
│   ├── metrics.csv
│   ├── test_predictions.csv
│   ├── test_keys.csv
│   ├── evaluation_dataset.csv
│   ├── price_scale_metrics.csv
│   └── mlp_training_history.csv
│
├── src/
│   ├── config.py                        ← global configuration (paths, params, feature lists)
│   ├── data_preprocessing.py            ← data ingestion, filtering, and cleaning
│   ├── feature_engineering.py           ← temporal, location, and target feature construction
│   ├── eda.py                           ← exploratory data analysis and figure generation
│   ├── model_training.py                ← Ridge, Random Forest, and MLP training pipelines
│   ├── evaluation.py                    ← metrics, diagnostic plots, interaction analysis
│   └── dashboard.py                     ← interactive Streamlit dashboard
│
├── requirements.txt                     ← Python package dependencies
└── README.md
```

---

## Requirements

- **Python 3.12+**
- **PyCharm** (recommended IDE) or any Python 3.12+ - compatible environment

Install all dependencies with:

```bash
pip install -r requirements.txt
```

### Key Dependencies

| Package | Purpose |
|---|---|
| pandas | Data manipulation and preprocessing |
| numpy | Numerical computing and metric calculation |
| scikit-learn | Ridge Regression, Random Forest, preprocessing pipelines |
| category-encoders | Target encoding for high-cardinality location features |
| torch (PyTorch) | Custom MLP neural network implementation |
| pyarrow | Parquet file storage for feature-engineered dataset |
| matplotlib | All EDA figures and evaluation diagnostic plots |
| streamlit | Interactive multi-page research dashboard |
| joblib | Model serialisation for Ridge and Random Forest |

---

## Execution Order

Run the pipeline modules **in this exact sequence** from the project root directory:

### Step 1 — Data Preprocessing
```bash
python -m src.data_preprocessing
```
Reads `data/raw/pp-2025.csv`, applies filters (Greater London, standard residential, 2025, price bounds), cleans and normalises fields, and saves `data/processed/pp_clean.csv`.

### Step 2 — Feature Engineering
```bash
python -m src.feature_engineering
```
Loads the clean dataset, extracts temporal features (year, month, cyclical sin/cos encoding), hierarchical location features (postcode district, postcode area), applies log(1+price) target transformation, and saves `data/processed/pp_features.parquet`.

### Step 3 — Exploratory Data Analysis
```bash
python -m src.eda
```
Generates all EDA figures (price distributions, property type counts, district rankings, postcode variation, monthly trend, correlation heatmap, interaction plots) and saves them to `figures/`. Also saves summary CSV tables to `results/`.

### Step 4 — Model Training
```bash
python -m src.model_training
```
Loads the feature dataset, applies a time-aware train/test split (cutoff: 1 October 2025), fits count encoders and target encoders on training data only, trains Ridge Regression, Random Forest, and the custom MLP, saves all models to `models/`, and saves `results/metrics.csv` and `results/test_predictions.csv`.

### Step 5 — Evaluation
```bash
python -m src.evaluation
```
Loads the saved predictions, computes diagnostic plots (predicted vs actual, residual histograms, feature importance, MAE by district, MAE by property type, interaction heatmap), generates the MLP training curve, and saves price-scale metrics to `results/price_scale_metrics.csv`.

### Step 6 — Dashboard (optional)
```bash
streamlit run src/dashboard.py
```
Launches the interactive Streamlit dashboard in your browser. Navigate between five sections: Project Overview, EDA Snapshot, Model Results, Error and Interaction Analysis, and Conclusion and Future Work.

---

## Key Configuration

All global settings are managed in `src/config.py`. Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `DATA_FILTER.county` | `GREATER LONDON` | Geographic scope filter |
| `DATA_FILTER.date_min` | `2025-01-01` | Start date filter |
| `DATA_FILTER.date_max` | `2025-12-31` | End date filter |
| `DATA_FILTER.min_price` | `10,000` | Lower price bound (£) |
| `DATA_FILTER.max_price` | `5,000,000` | Upper price bound (£) |
| `LOG_TARGET` | `True` | Apply log(1+price) target transformation |
| `TIME_AWARE_SPLIT` | `True` | Use temporal rather than random train/test split |
| `TIME_SPLIT_CUTOFF` | `2025-10-01` | Cutoff date for time-aware split |
| `RANDOM_SEED` | `42` | Global reproducibility seed |
| `RF_PARAMS.n_estimators` | `400` | Number of trees in Random Forest |
| `MLP_PARAMS.hidden_layers` | `[256, 128, 64]` | MLP hidden layer sizes |
| `MLP_PARAMS.epochs` | `60` | Maximum training epochs (early stopping applied) |

---

## Model Summary

| Model | Encoding | RMSE | MAE | R² | MAE (£) | MdAPE |
|---|---|---|---|---|---|---|
| Ridge Regression | One-hot | 0.343 | 0.253 | 0.583 | £139,450 | 18.24% |
| Random Forest | Target | 0.346 | 0.254 | 0.576 | £138,144 | 17.17% |
| MLP Neural Network | Target | 0.364 | 0.271 | 0.532 | £439,209 | 75.93% |

*All primary metrics computed on log-price scale. Price-scale metrics back-transformed via expm1.*  
*Test set: 10,980 observations (October–November 2025).*

---

## Reproducibility

All results are fully reproducible from the raw dataset using the execution steps above. The random seed is fixed at 42 across all modules. Model artefacts, metrics CSVs, and figures are saved automatically at each step. The time-aware split is deterministic given the cutoff date and requires no random seed for the split itself.

---

## Ethical Statement

The HM Land Registry Price Paid Data is released under the **Open Government Licence v3.0** and contains no personally identifiable information. This project was conducted solely for academic research purposes at the University of Hertfordshire. No personal data was collected, stored, or shared beyond the anonymised government-released transaction records.

---

## License

This project is submitted in partial fulfilment of the requirements for the degree of Master of Science in Data Science at the University of Hertfordshire. All code is the original work of the author unless otherwise attributed.

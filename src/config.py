"""
config.py
─────────────────────────────────────────────────────────────────────────────
Centralised path and hyperparameter configuration for the
Heart Stroke Prediction project.

Usage:
    from src.config import RAW_DATA_PATH, FIGURES_DIR, TARGET_COLUMN
─────────────────────────────────────────────────────────────────────────────
"""

from pathlib import Path

# ── Project root (one level above this file) ──────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ── Data paths ─────────────────────────────────────────────────────────────
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# ── Output paths ───────────────────────────────────────────────────────────
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"

# ── Column names ───────────────────────────────────────────────────────────
TARGET_COLUMN = "stroke"
ID_COLUMN = "id"

CATEGORICAL_COLUMNS = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]

NUMERICAL_COLUMNS = [
    "age",
    "avg_glucose_level",
    "bmi",
]

# ── Train / test split ─────────────────────────────────────────────────────
TEST_SIZE = 0.20
RANDOM_STATE = 42

# ── Model hyperparameters ──────────────────────────────────────────────────
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 300,
    "random_state": RANDOM_STATE,
    "solver": "lbfgs",
}

DECISION_TREE_PARAMS = {
    "random_state": RANDOM_STATE,
    "max_depth": None,      # Set to an int (e.g. 5) to reduce overfitting
    "min_samples_leaf": 1,
}

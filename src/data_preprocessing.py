"""
data_preprocessing.py
─────────────────────────────────────────────────────────────────────────────
Preprocessing pipeline for the Healthcare Stroke Dataset.

Steps:
  1. Load CSV
  2. Drop the ID column (not a feature)
  3. Impute missing BMI values with the column median
  4. One-hot encode categorical columns
  5. Scale numerical features with StandardScaler
  6. Train/test split (80/20, stratified on target)

Usage:
    from src.data_preprocessing import load_and_preprocess

    X_train, X_test, y_train, y_test = load_and_preprocess("data/raw/healthcare-dataset-stroke-data.csv")
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    TARGET_COLUMN,
    ID_COLUMN,
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
    TEST_SIZE,
    RANDOM_STATE,
)


# ── Public API ──────────────────────────────────────────────────────────────

def load_and_preprocess(
    csv_path: str,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    scale_features: bool = True,
) -> tuple:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    csv_path : str
        Path to the raw CSV file.
    test_size : float
        Fraction of data held out for testing (default 0.20).
    random_state : int
        Seed for reproducibility.
    scale_features : bool
        If True, applies StandardScaler to numerical columns.

    Returns
    -------
    X_train, X_test, y_train, y_test : pd.DataFrame / pd.Series
    """
    df = load_data(csv_path)
    df = drop_id_column(df)
    df = impute_bmi(df)
    df = encode_categoricals(df)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if scale_features:
        X_train, X_test = _scale_numericals(X_train, X_test)

    return X_train, X_test, y_train, y_test


# ── Internal helpers ────────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame:
    """Load raw CSV into a DataFrame."""
    df = pd.read_csv(csv_path)
    print(f"[data] Loaded {len(df):,} rows × {df.shape[1]} columns from {csv_path}")
    return df


def drop_id_column(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the patient ID column — not a predictive feature."""
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])
    return df


def impute_bmi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing BMI values with the column median.
    The BMI column has ~201 missing values (~3.9% of 5,110 records).
    Median imputation is robust to skew and preferred over mean here.
    """
    if "bmi" in df.columns and df["bmi"].isna().any():
        median_bmi = df["bmi"].median()
        n_missing = df["bmi"].isna().sum()
        df["bmi"] = df["bmi"].fillna(median_bmi)
        print(f"[data] Imputed {n_missing} missing BMI values with median ({median_bmi:.2f})")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode all categorical columns.
    drop_first=True avoids dummy variable multicollinearity.
    """
    cols_to_encode = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)
    return df


def _scale_numericals(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit StandardScaler on training data, transform both splits.
    Scaler is fit only on X_train to prevent data leakage.
    """
    num_cols = [c for c in NUMERICAL_COLUMNS if c in X_train.columns]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    return X_train, X_test

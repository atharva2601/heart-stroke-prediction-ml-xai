"""
train_models.py
─────────────────────────────────────────────────────────────────────────────
Model training functions for the Heart Stroke Prediction pipeline.

Supported models:
  - Logistic Regression  (sklearn)
  - Decision Tree        (sklearn)

Hyperparameters are sourced from src/config.py for easy tuning.

Usage:
    from src.train_models import train_logistic_regression, train_decision_tree

    lr_model = train_logistic_regression(X_train, y_train)
    dt_model = train_decision_tree(X_train, y_train)
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import LOGISTIC_REGRESSION_PARAMS, DECISION_TREE_PARAMS


def train_logistic_regression(
    X_train,
    y_train,
    **kwargs,
) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.

    Parameters
    ----------
    X_train : array-like
        Training features.
    y_train : array-like
        Training labels (binary: 0 = no stroke, 1 = stroke).
    **kwargs
        Optional overrides for any parameter in LOGISTIC_REGRESSION_PARAMS.

    Returns
    -------
    LogisticRegression
        Fitted model.

    Notes
    -----
    - Uses L2 regularisation by default (solver='lbfgs').
    - max_iter=300 avoids convergence warnings on this dataset.
    - For class-imbalance correction, pass class_weight='balanced'.
    """
    params = {**LOGISTIC_REGRESSION_PARAMS, **kwargs}
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    print(f"[train] Logistic Regression fitted — params: {params}")
    return model


def train_decision_tree(
    X_train,
    y_train,
    **kwargs,
) -> DecisionTreeClassifier:
    """
    Train a Decision Tree classifier.

    Parameters
    ----------
    X_train : array-like
        Training features.
    y_train : array-like
        Training labels (binary: 0 = no stroke, 1 = stroke).
    **kwargs
        Optional overrides for any parameter in DECISION_TREE_PARAMS.

    Returns
    -------
    DecisionTreeClassifier
        Fitted model.

    Notes
    -----
    - max_depth=None (no constraint) by default — set to e.g. 5 in config.py
      to reduce overfitting.
    - For class-imbalance correction, pass class_weight='balanced'.
    """
    params = {**DECISION_TREE_PARAMS, **kwargs}
    model = DecisionTreeClassifier(**params)
    model.fit(X_train, y_train)
    print(f"[train] Decision Tree fitted — params: {params}")
    return model

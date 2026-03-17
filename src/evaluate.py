"""
evaluate.py
─────────────────────────────────────────────────────────────────────────────
Evaluation utilities for the Heart Stroke Prediction pipeline.

Functions:
  - evaluate_classifier      : compute accuracy, report, confusion matrix
  - save_classification_report : write report to .txt file
  - save_confusion_matrix_plot : save a labelled confusion matrix PNG

Usage:
    from src.evaluate import evaluate_classifier, save_confusion_matrix_plot

    results = evaluate_classifier(model, X_test, y_test)
    print(results["classification_report"])
    save_confusion_matrix_plot(results["confusion_matrix"], "results/figures/cm.png")
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def evaluate_classifier(model, X_test, y_test, target_names: list[str] | None = None) -> dict:
    """
    Evaluate a fitted classifier on the test set.

    Parameters
    ----------
    model : sklearn estimator
        A fitted model with a .predict() method.
    X_test : array-like
        Test features.
    y_test : array-like
        True labels.
    target_names : list of str, optional
        Label names for the classification report (e.g. ["No Stroke", "Stroke"]).

    Returns
    -------
    dict with keys:
        accuracy           : float
        classification_report : str
        confusion_matrix   : np.ndarray (2×2)
        y_pred             : np.ndarray
    """
    if target_names is None:
        target_names = ["No Stroke", "Stroke"]

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names)
    cm = confusion_matrix(y_test, y_pred)

    print(f"[eval] Accuracy: {acc:.4f}  ({acc * 100:.2f}%)")
    print(report)

    return {
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }


def save_classification_report(report_text: str, output_path: str) -> None:
    """
    Save a classification report string to a .txt file.

    Parameters
    ----------
    report_text : str
        Output of sklearn's classification_report().
    output_path : str
        Destination file path (created if missing).
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(report_text, encoding="utf-8")
    print(f"[eval] Report saved → {output_path}")


def save_confusion_matrix_plot(
    cm,
    output_path: str,
    title: str = "Confusion Matrix",
    display_labels: list[str] | None = None,
) -> None:
    """
    Save a labelled confusion matrix plot as a PNG.

    Parameters
    ----------
    cm : np.ndarray
        2×2 confusion matrix from sklearn.
    output_path : str
        Destination PNG path.
    title : str
        Plot title.
    display_labels : list of str, optional
        Axis labels (default: ["No Stroke", "Stroke"]).
    """
    if display_labels is None:
        display_labels = ["No Stroke", "Stroke"]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval] Confusion matrix saved → {output_path}")

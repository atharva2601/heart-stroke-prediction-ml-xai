"""
utils.py
─────────────────────────────────────────────────────────────────────────────
Shared utility functions for the Heart Stroke Prediction project.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    """
    Create a directory (and all parents) if it does not already exist.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    Path
        The resolved path object.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_metrics_json(metrics: dict, output_path: str | Path) -> None:
    """
    Serialise a metrics dictionary to a JSON file.

    Parameters
    ----------
    metrics : dict
        Dictionary of metric names → values (must be JSON-serialisable).
    output_path : str or Path
        Destination .json file path.
    """
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[utils] Metrics saved → {output_path}")


def print_section(title: str, width: int = 60) -> None:
    """Print a formatted section header to stdout for readable notebook output."""
    bar = "─" * width
    print(f"\n{bar}\n  {title}\n{bar}")


def check_data_file(csv_path: str | Path) -> bool:
    """
    Check whether the dataset CSV exists and print a helpful message if not.

    Returns
    -------
    bool
        True if the file exists, False otherwise.
    """
    p = Path(csv_path)
    if p.exists():
        print(f"[utils] Dataset found: {p}")
        return True
    else:
        print(
            f"\n[utils] ⚠️  Dataset not found at: {p}\n"
            "  Download it from Kaggle:\n"
            "  https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset\n"
            f"  Then place it at:  {p}\n"
        )
        return False

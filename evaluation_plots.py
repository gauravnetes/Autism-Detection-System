"""
Save standard classification evaluation figures (confusion matrix, ROC).
Use after validation/test evaluation with labels and predicted probabilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, confusion_matrix


PathLike = Union[str, Path]


def save_confusion_matrix_image(
    cm: np.ndarray,
    out_path: PathLike,
    class_names: Sequence[str] = ("Control", "Autism"),
    title: str = "Confusion matrix (validation)",
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve_image(
    y_true: np.ndarray,
    y_score: np.ndarray,
    out_path: PathLike,
    title: str = "ROC curve (validation)",
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax, name="Model")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_and_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    out_dir: PathLike,
    prefix: str = "val",
) -> None:
    """Write confusion matrix and ROC into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    save_confusion_matrix_image(cm, out_dir / f"{prefix}_confusion_matrix.png")
    save_roc_curve_image(y_true, y_prob, out_dir / f"{prefix}_roc_curve.png")

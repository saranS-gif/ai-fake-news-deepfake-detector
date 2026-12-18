"""Shared evaluation metrics, confusion matrix plotting, and artifact export."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import ID2LABEL, LABEL_NAMES  # noqa: E402


def compute_eer(y_true: np.ndarray, fake_scores: np.ndarray) -> Optional[float]:
    """Compute Equal Error Rate (EER) from binary labels (0=REAL, 1=FAKE) and P(FAKE)."""
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, fake_scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str,
) -> None:
    """Render and save a labeled confusion matrix PNG."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    df: pd.DataFrame,
    results_dir: Path,
    prefix: str,
    title: str,
    include_eer: bool = False,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, optional EER, and save artifacts."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    y_pred = np.argmax(probs, axis=1)
    fake_probs = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

    roc_auc = float(roc_auc_score(y_true, fake_probs)) if len(np.unique(y_true)) == 2 else None
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics: Dict[str, object] = {
        "name": prefix,
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "labels": LABEL_NAMES,
    }
    if include_eer:
        metrics["eer"] = compute_eer(y_true, fake_probs)

    (results_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report_dict).transpose().to_csv(results_dir / f"{prefix}_classification_report.csv")
    plot_confusion_matrix(cm, LABEL_NAMES, results_dir / f"{prefix}_confusion_matrix.png", title=title)

    pred_df = df.copy().reset_index(drop=True)
    pred_df["pred_label"] = y_pred
    pred_df["pred_name"] = [ID2LABEL[int(p)] for p in y_pred]
    pred_df["prob_real"] = probs[:, 0]
    pred_df["prob_fake"] = fake_probs
    pred_df.to_csv(results_dir / f"{prefix}_predictions.csv", index=False)

    print(f"[{prefix}] Accuracy={metrics['accuracy']:.4f} Precision={metrics['precision']:.4f} "
          f"Recall={metrics['recall']:.4f} F1={metrics['f1_score']:.4f}")
    return metrics, pred_df

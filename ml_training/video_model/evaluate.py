"""Evaluation script for the Xception + LSTM video deepfake classifier."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from video_model.preprocess import ID2LABEL, LABEL_NAMES, VideoSequenceDataset  # noqa: E402

DEFAULT_MODEL_PATH = ML_ROOT / "saved_models" / "video_model" / "video_xception_lstm.keras"
DEFAULT_RESULTS_DIR = ML_ROOT / "results" / "video"


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], output_path: Path, title: str) -> None:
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
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_video_model(
    model_path: Path,
    split_df: pd.DataFrame,
    results_dir: Path,
    batch_size: int = 8,
    split_name: str = "test",
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Evaluate a saved Keras video model on a manifest split."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(str(model_path))
    seq = VideoSequenceDataset(split_df, batch_size=batch_size, shuffle=False, augment=False)
    probs = model.predict(seq, verbose=0)

    y_true = split_df["label"].astype(int).to_numpy()
    y_pred = np.argmax(probs, axis=1)
    fake_probs = probs[:, 1]
    roc_auc = float(roc_auc_score(y_true, fake_probs)) if len(np.unique(y_true)) == 2 else None

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "split": split_name,
        "num_videos": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "labels": LABEL_NAMES,
    }

    (results_dir / f"{split_name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(results_dir / f"{split_name}_classification_report.csv")
    plot_confusion_matrix(
        cm,
        LABEL_NAMES,
        results_dir / f"{split_name}_confusion_matrix.png",
        title=f"Video Xception+LSTM Confusion Matrix ({split_name})",
    )

    pred_df = split_df.copy().reset_index(drop=True)
    pred_df["pred_label"] = y_pred
    pred_df["pred_name"] = [ID2LABEL[int(p)] for p in y_pred]
    pred_df["prob_real"] = probs[:, 0]
    pred_df["prob_fake"] = probs[:, 1]
    pred_df.to_csv(results_dir / f"{split_name}_predictions.csv", index=False)

    return metrics, pred_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved Xception+LSTM video deepfake model.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}. Run preprocess.py or train.py first.")
    manifest_df = pd.read_csv(args.manifest)
    split_df = manifest_df[manifest_df["split"] == args.split].reset_index(drop=True)
    if split_df.empty:
        raise ValueError(f"No rows found for split='{args.split}' in {args.manifest}.")
    metrics, _ = evaluate_video_model(
        model_path=args.model_path,
        split_df=split_df,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        split_name=args.split,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

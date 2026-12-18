"""Evaluation utilities and CLI for the trained ViT image deepfake classifier."""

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
os.environ.setdefault("USE_TF", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import ViTForImageClassification, ViTImageProcessor

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from image_model.preprocess import ID2LABEL, LABEL_NAMES, build_vit_transforms  # noqa: E402

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "image_model"
DEFAULT_RESULTS_DIR = ML_ROOT / "results" / "image"


class ImagePathDataset(Dataset):
    """PyTorch Dataset backed by image file paths and integer binary labels."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
            pixel_values = self.transform(rgb)
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], output_path: Path, title: str) -> None:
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
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_vit_model(
    model_dir: Path,
    test_df: pd.DataFrame,
    results_dir: Path,
    batch_size: int = 16,
    split_name: str = "test",
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Evaluate a saved ViT image classifier on a split DataFrame and write reports."""
    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = ViTImageProcessor.from_pretrained(str(model_dir))
    model = ViTForImageClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    image_size = processor.size["height"] if isinstance(processor.size, dict) else int(processor.size)
    _, eval_tf = build_vit_transforms(image_size, processor.image_mean, processor.image_std)
    dataset = ImagePathDataset(test_df, eval_tf)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs: List[np.ndarray] = []
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            outputs = model(pixel_values=pixel_values)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["labels"].numpy().tolist())

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.array(all_labels, dtype=int)
    y_pred = np.array(all_preds, dtype=int)

    fake_probs = probs_arr[:, 1] if probs_arr.shape[1] > 1 else probs_arr[:, 0]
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

    metrics = {
        "split": split_name,
        "num_samples": int(len(y_true)),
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
    pd.DataFrame(report_dict).transpose().to_csv(results_dir / f"{split_name}_classification_report.csv")
    plot_confusion_matrix(
        cm,
        LABEL_NAMES,
        results_dir / f"{split_name}_confusion_matrix.png",
        title=f"Image ViT Confusion Matrix ({split_name})",
    )

    pred_df = test_df.copy().reset_index(drop=True)
    pred_df["pred_label"] = y_pred
    pred_df["pred_name"] = [ID2LABEL[int(p)] for p in y_pred]
    pred_df["prob_real"] = probs_arr[:, 0]
    pred_df["prob_fake"] = probs_arr[:, 1]
    pred_df.to_csv(results_dir / f"{split_name}_predictions.csv", index=False)

    return metrics, pred_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained ViT image deepfake model.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Split manifest not found: {args.manifest}. Run preprocess.py or train.py first.")
    manifest_df = pd.read_csv(args.manifest)
    split_df = manifest_df[manifest_df["split"] == args.split].reset_index(drop=True)
    if split_df.empty:
        raise ValueError(f"No rows found for split='{args.split}' in {args.manifest}.")

    metrics, _ = evaluate_vit_model(
        model_dir=args.model_dir,
        test_df=split_df,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        split_name=args.split,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

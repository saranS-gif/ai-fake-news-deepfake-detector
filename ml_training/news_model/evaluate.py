"""Evaluation script for TF-IDF + Logistic Regression and optional BERT/DistilBERT news models."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib_cache")
os.environ.setdefault("USE_TF", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from news_model.preprocess import ID2LABEL, LABEL_NAMES  # noqa: E402

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "news_model"
DEFAULT_RESULTS_DIR = ML_ROOT / "results" / "news"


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


def _save_eval_outputs(
    y_true: np.ndarray,
    probs: np.ndarray,
    df: pd.DataFrame,
    results_dir: Path,
    prefix: str,
    title: str,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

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
        "model_prefix": prefix,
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

    (results_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(results_dir / f"{prefix}_classification_report.csv")
    plot_confusion_matrix(cm, LABEL_NAMES, results_dir / f"{prefix}_confusion_matrix.png", title=title)

    pred_df = df.copy().reset_index(drop=True)
    pred_df["pred_label"] = y_pred
    pred_df["pred_name"] = [ID2LABEL[int(p)] for p in y_pred]
    pred_df["prob_real"] = probs[:, 0]
    pred_df["prob_fake"] = probs[:, 1]
    pred_df.to_csv(results_dir / f"{prefix}_predictions.csv", index=False)
    return metrics, pred_df


def evaluate_tfidf_model(
    pipeline_path: Path,
    split_df: pd.DataFrame,
    results_dir: Path,
    split_name: str = "test",
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Evaluate saved TF-IDF + Logistic Regression pipeline."""
    with Path(pipeline_path).open("rb") as handle:
        pipeline = pickle.load(handle)
    probs = pipeline.predict_proba(split_df["text"].astype(str).tolist())
    y_true = split_df["label"].astype(int).to_numpy()
    return _save_eval_outputs(
        y_true=y_true,
        probs=probs,
        df=split_df,
        results_dir=results_dir,
        prefix=f"tfidf_{split_name}",
        title=f"News TF-IDF + Logistic Regression ({split_name})",
    )


def evaluate_transformer_model(
    transformer_dir: Path,
    split_df: pd.DataFrame,
    results_dir: Path,
    batch_size: int = 16,
    max_length: int = 256,
    split_name: str = "test",
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Evaluate saved DistilBERT/BERT sequence classification model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(transformer_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(transformer_dir)).to(device)
    model.eval()

    texts = split_df["text"].astype(str).tolist()
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = split_df["label"].astype(int).to_numpy()
    return _save_eval_outputs(
        y_true=y_true,
        probs=probs_arr,
        df=split_df,
        results_dir=results_dir,
        prefix=f"transformer_{split_name}",
        title=f"News Transformer ({split_name})",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained fake news model(s).")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--model-type", type=str, default="auto", choices=["auto", "tfidf", "transformer"])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}. Run preprocess.py or train.py first.")
    manifest_df = pd.read_csv(args.manifest)
    split_df = manifest_df[manifest_df["split"] == args.split].reset_index(drop=True)
    if split_df.empty:
        raise ValueError(f"No rows found for split='{args.split}' in {args.manifest}.")

    results: Dict[str, object] = {}
    tfidf_path = args.model_dir / "tfidf_logreg_pipeline.pkl"
    transformer_dir = args.model_dir / "transformer"

    if args.model_type in {"auto", "tfidf"} and tfidf_path.exists():
        m, _ = evaluate_tfidf_model(tfidf_path, split_df, args.results_dir, split_name=args.split)
        results["tfidf"] = m

    if args.model_type in {"auto", "transformer"} and transformer_dir.exists():
        m, _ = evaluate_transformer_model(
            transformer_dir,
            split_df,
            args.results_dir,
            batch_size=args.batch_size,
            split_name=args.split,
        )
        results["transformer"] = m

    if not results:
        raise FileNotFoundError(f"No saved news models found in {args.model_dir} for model-type={args.model_type}.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

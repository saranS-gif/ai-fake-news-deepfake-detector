"""Train TF-IDF + Logistic Regression (primary) and optional DistilBERT/BERT fake news models."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Dict

os.environ.setdefault("USE_TF", "0")

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from news_model.evaluate import evaluate_tfidf_model, evaluate_transformer_model  # noqa: E402
from news_model.preprocess import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    ID2LABEL,
    LABEL2ID,
    load_news_dataset,
    save_news_manifests,
    split_news_dataset,
)

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "news_model"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NewsTextDataset(Dataset):
    """Tokenized PyTorch Dataset for BERT / DistilBERT sequence classification."""

    def __init__(self, texts, labels, tokenizer, max_length: int = 256):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_tfidf_logreg(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    results_dir: Path,
    max_features: int = 25000,
    seed: int = 42,
) -> Dict[str, object]:
    """Fit TF-IDF + Logistic Regression ONLY on training split and save combined pipeline."""
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )

    pipeline.fit(train_df["text"].astype(str).tolist(), train_df["label"].astype(int).tolist())

    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = output_dir / "tfidf_logreg_pipeline.pkl"
    with pipeline_path.open("wb") as handle:
        pickle.dump(pipeline, handle)

    val_metrics, _ = evaluate_tfidf_model(pipeline_path, val_df, results_dir, split_name="val")
    test_metrics, _ = evaluate_tfidf_model(pipeline_path, test_df, results_dir, split_name="test")
    print(f"Saved TF-IDF + Logistic Regression pipeline to: {pipeline_path}")
    return {"val": val_metrics, "test": test_metrics}


def _compute_hf_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def train_transformer(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    results_dir: Path,
    backbone: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 16,
    max_length: int = 256,
    lr: float = 2e-5,
    seed: int = 42,
) -> Dict[str, object]:
    """Train DistilBERT/BERT sequence classifier on train split with validation checkpointing."""
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        backbone,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_ds = NewsTextDataset(train_df["text"].astype(str).tolist(), train_df["label"].tolist(), tokenizer, max_length)
    val_ds = NewsTextDataset(val_df["text"].astype(str).tolist(), val_df["label"].tolist(), tokenizer, max_length)

    transformer_dir = output_dir / "transformer"
    checkpoints_dir = results_dir / "transformer_checkpoints"
    transformer_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        seed=seed,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=_compute_hf_metrics,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    trainer.save_model(str(transformer_dir))
    tokenizer.save_pretrained(str(transformer_dir))
    print(f"Saved Transformer model to: {transformer_dir}")

    test_metrics, _ = evaluate_transformer_model(
        transformer_dir,
        test_df,
        results_dir,
        batch_size=batch_size,
        max_length=max_length,
        split_name="test",
    )
    return {"test": test_metrics}


def parse_args() -> argparse.Namespace:
    default_bs = 16 if torch.cuda.is_available() else 8
    parser = argparse.ArgumentParser(description="Train fake news detection model(s).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--input-file", type=Path, default=None)
    parser.add_argument("--text-col", type=str, default=None)
    parser.add_argument("--title-col", type=str, default=None)
    parser.add_argument("--label-col", type=str, default=None)
    parser.add_argument("--liar-half-true", choices=["exclude", "fake", "real"], default="exclude")
    parser.add_argument("--keep-datelines", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--model-type", choices=["tfidf", "transformer", "both"], default="tfidf")
    parser.add_argument("--max-features", type=int, default=25000)
    parser.add_argument("--backbone", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=default_bs)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick smoke runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    df, stats = load_news_dataset(
        data_dir=args.data_dir,
        input_file=args.input_file,
        text_col=args.text_col,
        title_col=args.title_col,
        label_col=args.label_col,
        liar_half_true=args.liar_half_true,
        strip_datelines=not args.keep_datelines,
    )
    train_df, val_df, test_df = split_news_dataset(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)

    if args.max_samples:
        train_df = train_df.head(args.max_samples).reset_index(drop=True)
        val_df = val_df.head(args.max_samples).reset_index(drop=True)
        test_df = test_df.head(args.max_samples).reset_index(drop=True)

    save_news_manifests(train_df, val_df, test_df, args.results_dir, stats=stats)

    summary: Dict[str, object] = {}
    comparison_rows = []

    if args.model_type in {"tfidf", "both"}:
        tfidf_res = train_tfidf_logreg(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            output_dir=args.output_dir,
            results_dir=args.results_dir,
            max_features=args.max_features,
            seed=args.seed,
        )
        summary["tfidf_logreg"] = tfidf_res["test"]
        comparison_rows.append({"model": "TF-IDF + Logistic Regression", **tfidf_res["test"]})

    if args.model_type in {"transformer", "both"}:
        tr_res = train_transformer(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            output_dir=args.output_dir,
            results_dir=args.results_dir,
            backbone=args.backbone,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_length=args.max_length,
            lr=args.lr,
            seed=args.seed,
        )
        summary["transformer"] = tr_res["test"]
        comparison_rows.append({"model": args.backbone, **tr_res["test"]})

    if comparison_rows:
        pd.DataFrame(comparison_rows).to_csv(args.results_dir / "model_comparison.csv", index=False)

    config_payload = {
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "strip_datelines": not args.keep_datelines,
        "trained_models": list(summary.keys()),
        "transformer_backbone": args.backbone if "transformer" in summary else None,
        "max_length": args.max_length,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "model_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    print("Unseen Test Metrics:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

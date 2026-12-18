"""Train TF-IDF + Logistic Regression (and optional DistilBERT/BERT) on datasets/news/{Fake.csv,True.csv}."""

from __future__ import annotations

import argparse
import json
import os
import pickle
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

from config import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    ID2LABEL,
    LABEL2ID,
    NEWS_DATASET_DIR,
    NEWS_DEFAULTS,
    NEWS_MODEL_DIR,
    NEWS_RESULTS_DIR,
    set_global_seed,
)
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import (  # noqa: E402
    DatasetNotReadyError,
    load_news_dataset,
    save_split_summary,
    split_news_dataset,
)


class NewsTokenDataset(Dataset):
    """Tokenized PyTorch Dataset for optional DistilBERT/BERT training."""

    def __init__(self, texts, labels, tokenizer, max_length: int = 256):
        self.enc = tokenizer(list(texts), truncation=True, padding=True, max_length=max_length)
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _compute_hf_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def parse_args() -> argparse.Namespace:
    gpu = torch.cuda.is_available()
    parser = argparse.ArgumentParser(description="Train fake news classifier(s) on Fake.csv and True.csv.")
    parser.add_argument("--data-dir", type=Path, default=NEWS_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=NEWS_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=NEWS_RESULTS_DIR)
    parser.add_argument("--model-type", choices=["tfidf", "transformer", "both"], default="tfidf")
    parser.add_argument("--max-features", type=int, default=int(NEWS_DEFAULTS["max_features"]))
    parser.add_argument("--backbone", type=str, default=str(NEWS_DEFAULTS["transformer_backbone"]))
    parser.add_argument("--epochs", type=int, default=int(NEWS_DEFAULTS["epochs"]))
    parser.add_argument("--batch-size", type=int, default=16 if gpu else 8)
    parser.add_argument("--max-length", type=int, default=int(NEWS_DEFAULTS["max_length"]))
    parser.add_argument("--lr", type=float, default=float(NEWS_DEFAULTS["lr"]))
    parser.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--keep-datelines", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    print(f"[Fake News] Data dir: {args.data_dir} | Model type: {args.model_type}")

    try:
        df, stats = load_news_dataset(args.data_dir, strip_datelines=not args.keep_datelines)
        train_df, val_df, test_df = split_news_dataset(
            df, val_size=args.val_size, test_size=args.test_size, seed=args.seed
        )
    except (DatasetNotReadyError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    if args.max_samples:
        train_df = train_df.head(args.max_samples).reset_index(drop=True)
        val_df = val_df.head(args.max_samples).reset_index(drop=True)
        test_df = test_df.head(args.max_samples).reset_index(drop=True)

    save_split_summary(train_df, val_df, test_df, args.results_dir, stats=stats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = []

    if args.model_type in {"tfidf", "both"}:
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=args.max_features, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)),
            ]
        )
        pipeline.fit(train_df["text"].tolist(), train_df["label"].tolist())

        pipeline_path = args.output_dir / str(NEWS_DEFAULTS["pipeline_filename"])
        with pipeline_path.open("wb") as handle:
            pickle.dump(pipeline, handle)

        val_probs = pipeline.predict_proba(val_df["text"].tolist())
        evaluate_predictions(val_df["label"].to_numpy(), val_probs, val_df, args.results_dir, "tfidf_val", "News TF-IDF+LR (Validation)")

        test_probs = pipeline.predict_proba(test_df["text"].tolist())
        m_tfidf, _ = evaluate_predictions(test_df["label"].to_numpy(), test_probs, test_df, args.results_dir, "tfidf_test", "News TF-IDF+LR (Test)")
        comparison_rows.append({"model": "TF-IDF + Logistic Regression", **m_tfidf})
        print(f"[Fake News] Saved TF-IDF + Logistic Regression pipeline to {pipeline_path}")

    if args.model_type in {"transformer", "both"}:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        model = AutoModelForSequenceClassification.from_pretrained(args.backbone, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)

        train_ds = NewsTokenDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, args.max_length)
        val_ds = NewsTokenDataset(val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, args.max_length)

        transformer_dir = args.output_dir / "transformer"
        ckpt_dir = args.results_dir / "transformer_checkpoints"
        transformer_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(ckpt_dir),
                eval_strategy="epoch",
                save_strategy="epoch",
                learning_rate=args.lr,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                num_train_epochs=args.epochs,
                weight_decay=0.01,
                load_best_model_at_end=True,
                metric_for_best_model="f1_macro",
                greater_is_better=True,
                save_total_limit=1,
                seed=args.seed,
                fp16=torch.cuda.is_available(),
                report_to="none",
            ),
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=_compute_hf_metrics,
            processing_class=tokenizer,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        trainer.train()
        trainer.save_model(str(transformer_dir))
        tokenizer.save_pretrained(str(transformer_dir))

        best_tr = AutoModelForSequenceClassification.from_pretrained(str(transformer_dir)).to(device)
        best_tr.eval()
        texts = test_df["text"].tolist()
        all_probs = []
        with torch.no_grad():
            for i in range(0, len(texts), args.batch_size):
                enc = tokenizer(texts[i : i + args.batch_size], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)
                all_probs.append(torch.softmax(best_tr(**enc).logits, dim=-1).cpu().numpy())

        m_tr, _ = evaluate_predictions(
            test_df["label"].to_numpy(),
            np.concatenate(all_probs, axis=0),
            test_df,
            args.results_dir,
            "transformer_test",
            f"News {args.backbone} (Test)",
        )
        comparison_rows.append({"model": args.backbone, **m_tr})
        print(f"[Fake News] Saved Transformer model to {transformer_dir}")

    if comparison_rows:
        pd.DataFrame(comparison_rows).to_csv(args.results_dir / "model_comparison.csv", index=False)

    (args.output_dir / "model_config.json").write_text(
        json.dumps(
            {
                "id2label": ID2LABEL,
                "label2id": LABEL2ID,
                "strip_datelines": not args.keep_datelines,
                "transformer_backbone": args.backbone if args.model_type in {"transformer", "both"} else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

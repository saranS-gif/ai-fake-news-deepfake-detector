"""Train a ViT deepfake image classifier on local Windows datasets."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    ViTForImageClassification,
    ViTImageProcessor,
)

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from image_model.evaluate import ImagePathDataset, evaluate_vit_model  # noqa: E402
from image_model.preprocess import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    ID2LABEL,
    LABEL2ID,
    build_vit_transforms,
    create_splits,
    save_split_manifests,
    scan_image_dataset,
)

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "image_model"


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_batch_sizes() -> tuple[int, int]:
    """Select sensible train/eval batch sizes based on GPU availability."""
    if torch.cuda.is_available():
        return 32, 32
    return 8, 16


def collate_fn(examples):
    """Stack image tensors and integer labels into a Trainer batch."""
    return {
        "pixel_values": torch.stack([ex["pixel_values"] for ex in examples]),
        "labels": torch.stack([ex["labels"] for ex in examples]),
    }


def compute_metrics(eval_pred):
    """Compute accuracy, macro F1, and binary fake metrics during Trainer evaluation."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "precision_fake": float(precision_score(labels, preds, pos_label=1, zero_division=0)),
        "recall_fake": float(recall_score(labels, preds, pos_label=1, zero_division=0)),
    }


def parse_args() -> argparse.Namespace:
    default_train_bs, default_eval_bs = default_batch_sizes()
    parser = argparse.ArgumentParser(description="Train ViT model for REAL vs FAKE image detection.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--model-name",
        type=str,
        default="google/vit-base-patch16-224-in21k",
        help="Hugging Face ViT backbone (e.g., google/vit-base-patch16-224-in21k).",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch-size", type=int, default=default_train_bs)
    parser.add_argument("--eval-batch-size", type=int, default=default_eval_bs)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oversample-train", action="store_true", help="Oversample minority class ONLY on train split.")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze ViT encoder weights for fast CPU training.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap per split for quick smoke runs.")
    parser.add_argument("--no-corruption-check", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    return parser.parse_args()


def _cap_df(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples and len(df) > max_samples:
        return df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device_label = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device_label} | train_batch={args.train_batch_size} | eval_batch={args.eval_batch_size}")

    df, scan_stats = scan_image_dataset(
        args.data_dir,
        check_corruption=not args.no_corruption_check,
        deduplicate=not args.no_dedup,
    )
    train_df, val_df, test_df = create_splits(
        df,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    if args.max_samples:
        train_df = _cap_df(train_df, args.max_samples, args.seed)
        val_df = _cap_df(val_df, args.max_samples, args.seed)
        test_df = _cap_df(test_df, args.max_samples, args.seed)

    save_split_manifests(train_df, val_df, test_df, args.results_dir, stats=scan_stats)

    if args.oversample_train:
        ros = RandomOverSampler(random_state=args.seed)
        x_resampled, y_resampled = ros.fit_resample(train_df[["image_path", "label_name"]], train_df["label"])
        train_df = pd.DataFrame(x_resampled)
        train_df["label"] = y_resampled

    processor = ViTImageProcessor.from_pretrained(args.model_name)
    image_size = processor.size["height"] if isinstance(processor.size, dict) else int(processor.size)
    train_tf, eval_tf = build_vit_transforms(image_size, processor.image_mean, processor.image_std)

    train_dataset = ImagePathDataset(train_df, train_tf)
    val_dataset = ImagePathDataset(val_df, eval_tf)

    model = ViTForImageClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    if args.freeze_backbone:
        for param in model.vit.parameters():
            param.requires_grad = False
        print("ViT backbone frozen; training classification head only.")

    checkpoints_dir = args.results_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        logging_dir=str(args.results_dir / "logs"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        remove_unused_columns=False,
        seed=args.seed,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        processing_class=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))

    config_payload = {
        "backbone": args.model_name,
        "image_size": image_size,
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "device_trained": device_label,
    }
    (args.output_dir / "training_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    test_metrics, _ = evaluate_vit_model(
        model_dir=args.output_dir,
        test_df=test_df,
        results_dir=args.results_dir,
        batch_size=args.eval_batch_size,
        split_name="test",
    )
    print("Saved trained ViT model to:", args.output_dir)
    print("Unseen Test Metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()

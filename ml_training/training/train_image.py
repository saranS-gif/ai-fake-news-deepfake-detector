"""Train ViT image deepfake detector using datasets/image/{Train,Validation,Test}/{Real,Fake}."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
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

from config import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    ID2LABEL,
    IMAGE_DATASET_DIR,
    IMAGE_DEFAULTS,
    IMAGE_MODEL_DIR,
    IMAGE_RESULTS_DIR,
    LABEL2ID,
    set_global_seed,
)
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import (  # noqa: E402
    DatasetNotReadyError,
    ViTImageDataset,
    build_vit_transforms,
    save_split_summary,
    scan_image_dataset,
    split_image_dataset,
)


def _collate_fn(examples):
    return {
        "pixel_values": torch.stack([ex["pixel_values"] for ex in examples]),
        "labels": torch.stack([ex["labels"] for ex in examples]),
    }


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "precision": float(precision_score(labels, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, preds, pos_label=1, zero_division=0)),
    }


def parse_args() -> argparse.Namespace:
    gpu = torch.cuda.is_available()
    parser = argparse.ArgumentParser(description="Train ViT image deepfake classifier.")
    parser.add_argument("--data-dir", type=Path, default=IMAGE_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=IMAGE_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=IMAGE_RESULTS_DIR)
    parser.add_argument("--model-name", type=str, default=str(IMAGE_DEFAULTS["backbone"]))
    parser.add_argument("--epochs", type=int, default=int(IMAGE_DEFAULTS["epochs"]))
    parser.add_argument("--train-batch-size", type=int, default=32 if gpu else 8)
    parser.add_argument("--eval-batch-size", type=int, default=32 if gpu else 16)
    parser.add_argument("--lr", type=float, default=float(IMAGE_DEFAULTS["lr"]))
    parser.add_argument("--weight-decay", type=float, default=float(IMAGE_DEFAULTS["weight_decay"]))
    parser.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--oversample-train", action="store_true", help="Oversample minority class on train split only.")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze ViT encoder for faster CPU training.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap per split for quick runs.")
    parser.add_argument("--no-corruption-check", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Image ViT] Device: {device.type} | Data dir: {args.data_dir}")

    try:
        df, stats = scan_image_dataset(
            args.data_dir,
            check_corruption=not args.no_corruption_check,
            deduplicate=not args.no_dedup,
        )
        train_df, val_df, test_df = split_image_dataset(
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

    if args.oversample_train:
        ros = RandomOverSampler(random_state=args.seed)
        x_res, y_res = ros.fit_resample(train_df[["image_path", "label_name"]], train_df["label"])
        train_df = pd.DataFrame(x_res)
        train_df["label"] = y_res

    processor = ViTImageProcessor.from_pretrained(args.model_name)
    image_size = processor.size["height"] if isinstance(processor.size, dict) else int(processor.size)
    train_tf, eval_tf = build_vit_transforms(image_size, processor.image_mean, processor.image_std)

    train_ds = ViTImageDataset(train_df, train_tf)
    val_ds = ViTImageDataset(val_df, eval_tf)

    model = ViTForImageClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    if args.freeze_backbone:
        for param in model.vit.parameters():
            param.requires_grad = False
        print("[Image ViT] Encoder frozen; training classification head only.")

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
        warmup_ratio=float(IMAGE_DEFAULTS["warmup_ratio"]),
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
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=_collate_fn,
        compute_metrics=_compute_metrics,
        processing_class=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))
    (args.output_dir / "training_config.json").write_text(
        json.dumps({"backbone": args.model_name, "image_size": image_size, "id2label": ID2LABEL}, indent=2),
        encoding="utf-8",
    )

    # Evaluate saved model on unseen test set
    best_model = ViTForImageClassification.from_pretrained(str(args.output_dir)).to(device)
    best_model.eval()
    test_loader = DataLoader(ViTImageDataset(test_df, eval_tf), batch_size=args.eval_batch_size, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for batch in test_loader:
            outputs = best_model(pixel_values=batch["pixel_values"].to(device))
            all_probs.append(torch.softmax(outputs.logits, dim=-1).cpu().numpy())

    evaluate_predictions(
        y_true=test_df["label"].to_numpy(),
        probs=np.concatenate(all_probs, axis=0),
        df=test_df,
        results_dir=args.results_dir,
        prefix="image_test",
        title="Image ViT Confusion Matrix (Test)",
    )
    print(f"[Image ViT] Saved trained model to {args.output_dir}")


if __name__ == "__main__":
    main()

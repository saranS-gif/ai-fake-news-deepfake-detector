"""Train Xception + LSTM video deepfake classifier with source-grouped splits."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import Xception
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, LSTM, TimeDistributed
from tensorflow.keras.models import Sequential

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from video_model.evaluate import evaluate_video_model  # noqa: E402
from video_model.extract_frames import DEFAULT_FRAME_COUNT  # noqa: E402
from video_model.preprocess import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    ID2LABEL,
    LABEL2ID,
    VideoSequenceDataset,
    cache_split_frames,
    scan_video_dataset,
    split_by_source,
)

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "video_model"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_xception_lstm_model(
    frame_count: int = DEFAULT_FRAME_COUNT,
    frame_size: int = 128,
    lstm_units: int = 128,
    learning_rate: float = 1e-4,
    trainable_backbone: bool = False,
    weights: str = "imagenet",
) -> tf.keras.Model:
    """Build TimeDistributed(Xception) + LSTM temporal video classifier."""
    backbone = Xception(
        weights=weights,
        include_top=False,
        input_shape=(frame_size, frame_size, 3),
    )
    backbone.trainable = trainable_backbone

    model = Sequential(
        [
            tf.keras.layers.Input(shape=(frame_count, frame_size, frame_size, 3)),
            TimeDistributed(backbone),
            TimeDistributed(GlobalAveragePooling2D()),
            Dropout(0.5),
            LSTM(lstm_units, return_sequences=False),
            Dropout(0.5),
            Dense(64, activation="relu"),
            Dense(2, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history_dict: dict, output_path: Path) -> None:
    """Plot and save accuracy/loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history_dict.get("accuracy", []), label="Train")
    axes[0].plot(history_dict.get("val_accuracy", []), label="Validation")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history_dict.get("loss", []), label="Train")
    axes[1].plot(history_dict.get("val_loss", []), label="Validation")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    has_gpu = len(tf.config.list_physical_devices("GPU")) > 0
    default_bs = 12 if has_gpu else 4
    parser = argparse.ArgumentParser(description="Train Xception+LSTM model for REAL vs FAKE videos.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_RESULTS_DIR / "cached_frames")
    parser.add_argument("--frame-count", type=int, default=DEFAULT_FRAME_COUNT)
    parser.add_argument("--frame-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=default_bs)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-5)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-videos", type=int, default=0, help="Optional total cap for quick smoke runs.")
    parser.add_argument("--overwrite-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow device: {'GPU' if gpus else 'CPU'} | batch_size={args.batch_size}")

    df, scan_stats = scan_video_dataset(args.data_dir, metadata_csv=args.metadata_csv)
    if args.max_videos and len(df) > args.max_videos:
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(n=max(1, min(len(g), args.max_videos // 2)), random_state=args.seed)
        ).reset_index(drop=True)

    train_df, val_df, test_df = split_by_source(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)
    cached = cache_split_frames(
        {"train": train_df, "val": val_df, "test": test_df},
        cache_dir=args.cache_dir,
        frame_count=args.frame_count,
        output_size=(args.frame_size, args.frame_size),
        overwrite=args.overwrite_cache,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.concat([cached["train"], cached["val"], cached["test"]], ignore_index=True)
    manifest_df.to_csv(args.results_dir / "splits_manifest.csv", index=False)

    train_seq = VideoSequenceDataset(cached["train"], batch_size=args.batch_size, shuffle=True, augment=True, seed=args.seed)
    val_seq = VideoSequenceDataset(cached["val"], batch_size=args.batch_size, shuffle=False, augment=False, seed=args.seed)

    y_train = cached["train"]["label"].astype(int).to_numpy()
    classes = np.unique(y_train)
    weights_arr = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights_arr)}

    model_path = args.output_dir / "video_xception_lstm.keras"
    model = build_xception_lstm_model(
        frame_count=args.frame_count,
        frame_size=args.frame_size,
        learning_rate=args.lr,
        trainable_backbone=False,
    )

    callbacks = [
        ModelCheckpoint(str(model_path), monitor="val_accuracy", save_best_only=True, mode="max", verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    ]

    combined_history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}

    if args.warmup_epochs > 0:
        print(f"Stage 1: Training temporal head with frozen Xception ({args.warmup_epochs} epochs)...")
        hist1 = model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=args.warmup_epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )
        for key in combined_history:
            combined_history[key].extend([float(x) for x in hist1.history.get(key, [])])

    if args.fine_tune_epochs > 0:
        print(f"Stage 2: Fine-tuning top Xception layers ({args.fine_tune_epochs} epochs)...")
        xception_layer = model.layers[0].layer
        xception_layer.trainable = True
        for layer in xception_layer.layers[:-20]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist2 = model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=args.fine_tune_epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )
        for key in combined_history:
            combined_history[key].extend([float(x) for x in hist2.history.get(key, [])])

    if not model_path.exists():
        model.save(str(model_path))

    save_training_curves(combined_history, args.results_dir / "training_curves.png")

    config_payload = {
        "frame_count": args.frame_count,
        "frame_size": args.frame_size,
        "preprocessing": "rgb_xception_preprocess_input",
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "scan_stats": scan_stats,
    }
    (args.output_dir / "model_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    test_metrics, _ = evaluate_video_model(
        model_path=model_path,
        split_df=cached["test"],
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        split_name="test",
    )
    print("Saved video model to:", model_path)
    print("Unseen Test Metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()

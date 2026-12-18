"""Train Xception + LSTM video deepfake detector using datasets/video/{real,fake}."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import Xception
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, LSTM, TimeDistributed
from tensorflow.keras.models import Sequential

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    ID2LABEL,
    LABEL2ID,
    VIDEO_DATASET_DIR,
    VIDEO_DEFAULTS,
    VIDEO_MODEL_DIR,
    VIDEO_RESULTS_DIR,
    set_global_seed,
)
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import (  # noqa: E402
    DatasetNotReadyError,
    cache_video_frames,
    create_video_sequence_loader,
    save_split_summary,
    scan_video_dataset,
    split_video_dataset,
)


def build_video_model(
    frame_count: int = int(VIDEO_DEFAULTS["frame_count"]),
    frame_size: int = int(VIDEO_DEFAULTS["frame_size"]),
    lstm_units: int = int(VIDEO_DEFAULTS["lstm_units"]),
    learning_rate: float = float(VIDEO_DEFAULTS["lr"]),
    trainable_backbone: bool = False,
    weights: str = "imagenet",
) -> tf.keras.Model:
    """Build TimeDistributed(Xception) + GlobalAveragePooling2D + LSTM video model."""
    backbone = Xception(weights=weights, include_top=False, input_shape=(frame_size, frame_size, 3))
    backbone.trainable = trainable_backbone

    model = Sequential(
        [
            Input(shape=(frame_count, frame_size, frame_size, 3)),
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


def _save_curves(history_dict: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history_dict.get("accuracy", []), label="Train")
    axes[0].plot(history_dict.get("val_accuracy", []), label="Validation")
    axes[0].set_title("Video Model Accuracy")
    axes[0].legend()

    axes[1].plot(history_dict.get("loss", []), label="Train")
    axes[1].plot(history_dict.get("val_loss", []), label="Validation")
    axes[1].set_title("Video Model Loss")
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    gpus = len(tf.config.list_physical_devices("GPU")) > 0
    parser = argparse.ArgumentParser(description="Train Xception + LSTM video deepfake classifier.")
    parser.add_argument("--data-dir", type=Path, default=VIDEO_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=VIDEO_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=VIDEO_RESULTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=VIDEO_RESULTS_DIR / "cached_frames")
    parser.add_argument("--frame-count", type=int, default=int(VIDEO_DEFAULTS["frame_count"]))
    parser.add_argument("--frame-size", type=int, default=int(VIDEO_DEFAULTS["frame_size"]))
    parser.add_argument("--batch-size", type=int, default=12 if gpus else 4)
    parser.add_argument("--warmup-epochs", type=int, default=int(VIDEO_DEFAULTS["warmup_epochs"]))
    parser.add_argument("--fine-tune-epochs", type=int, default=int(VIDEO_DEFAULTS["fine_tune_epochs"]))
    parser.add_argument("--lr", type=float, default=float(VIDEO_DEFAULTS["lr"]))
    parser.add_argument("--fine-tune-lr", type=float, default=float(VIDEO_DEFAULTS["fine_tune_lr"]))
    parser.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-videos", type=int, default=0, help="Optional cap for quick runs.")
    parser.add_argument("--overwrite-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[Video Xception+LSTM] Device: {'GPU' if gpus else 'CPU'} | Data dir: {args.data_dir}")

    try:
        df, stats = scan_video_dataset(args.data_dir)
        if args.max_videos and len(df) > args.max_videos:
            df = df.groupby("label", group_keys=False).apply(
                lambda g: g.sample(n=max(1, min(len(g), args.max_videos // 2)), random_state=args.seed)
            ).reset_index(drop=True)
        train_df, val_df, test_df = split_video_dataset(
            df, val_size=args.val_size, test_size=args.test_size, seed=args.seed
        )
        cached = cache_video_frames(
            {"train": train_df, "val": val_df, "test": test_df},
            cache_dir=args.cache_dir,
            frame_count=args.frame_count,
            frame_size=args.frame_size,
            overwrite=args.overwrite_cache,
        )
    except (DatasetNotReadyError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    save_split_summary(cached["train"], cached["val"], cached["test"], args.results_dir, stats=stats)

    train_seq = create_video_sequence_loader(cached["train"], batch_size=args.batch_size, shuffle=True, augment=True, seed=args.seed)
    val_seq = create_video_sequence_loader(cached["val"], batch_size=args.batch_size, shuffle=False, augment=False, seed=args.seed)
    test_seq = create_video_sequence_loader(cached["test"], batch_size=args.batch_size, shuffle=False, augment=False, seed=args.seed)

    y_train = cached["train"]["label"].astype(int).to_numpy()
    classes = np.unique(y_train)
    cls_weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, cls_weights)}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / str(VIDEO_DEFAULTS["model_filename"])
    model = build_video_model(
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

    history_log = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    if args.warmup_epochs > 0:
        hist1 = model.fit(train_seq, validation_data=val_seq, epochs=args.warmup_epochs, class_weight=class_weight, callbacks=callbacks)
        for k in history_log:
            history_log[k].extend([float(x) for x in hist1.history.get(k, [])])

    if args.fine_tune_epochs > 0:
        xception_layer = model.layers[0].layer
        xception_layer.trainable = True
        for layer in xception_layer.layers[:-20]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist2 = model.fit(train_seq, validation_data=val_seq, epochs=args.fine_tune_epochs, class_weight=class_weight, callbacks=callbacks)
        for k in history_log:
            history_log[k].extend([float(x) for x in hist2.history.get(k, [])])

    if not model_path.exists():
        model.save(str(model_path))

    _save_curves(history_log, args.results_dir / "training_curves.png")
    (args.output_dir / "model_config.json").write_text(
        json.dumps(
            {
                "frame_count": args.frame_count,
                "frame_size": args.frame_size,
                "preprocessing": "rgb_xception_preprocess_input",
                "id2label": ID2LABEL,
                "label2id": LABEL2ID,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_model = tf.keras.models.load_model(str(model_path))
    probs = best_model.predict(test_seq, verbose=0)
    evaluate_predictions(
        y_true=cached["test"]["label"].to_numpy(),
        probs=probs,
        df=cached["test"],
        results_dir=args.results_dir,
        prefix="video_test",
        title="Video Xception+LSTM Confusion Matrix (Test)",
    )
    print(f"[Video Xception+LSTM] Saved trained model to {model_path}")


if __name__ == "__main__":
    main()

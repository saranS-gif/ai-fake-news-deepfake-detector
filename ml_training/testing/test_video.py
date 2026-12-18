"""Evaluate saved Xception + LSTM video model on test split or predict on a single video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import ID2LABEL, VIDEO_DEFAULTS, VIDEO_MODEL_DIR, VIDEO_RESULTS_DIR  # noqa: E402
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import (  # noqa: E402
    DatasetNotReadyError,
    create_video_sequence_loader,
    extract_uniform_video_frames,
)


def predict_single_video(video_path: Path, model_dir: Path = VIDEO_MODEL_DIR) -> dict:
    """Predict REAL or FAKE on a single video file."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    model_path = model_dir / str(VIDEO_DEFAULTS["model_filename"])
    if not model_path.exists():
        raise FileNotFoundError(f"Trained video model not found: {model_path}. Run training/train_video.py first.")

    cfg_path = model_dir / "model_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    frame_count = int(cfg.get("frame_count", VIDEO_DEFAULTS["frame_count"]))
    frame_size = int(cfg.get("frame_size", VIDEO_DEFAULTS["frame_size"]))

    frames = extract_uniform_video_frames(video_path, frame_count=frame_count, frame_size=frame_size)
    if frames is None:
        raise ValueError(f"Corrupt or unreadable video file: {video_path}")

    model = tf.keras.models.load_model(str(model_path))
    batch = tf.keras.applications.xception.preprocess_input(np.expand_dims(frames.astype(np.float32), axis=0))
    probs = model.predict(batch, verbose=0)[0]
    pred_id = int(np.argmax(probs))

    return {
        "result": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {"REAL": float(probs[0]), "FAKE": float(probs[1])},
        "note": "Confidence reflects model score on training distribution, not proof of authenticity.",
    }


def evaluate_test_split(
    model_dir: Path,
    manifest_path: Path,
    results_dir: Path,
    batch_size: int = 8,
) -> dict:
    """Evaluate saved Keras video model on the cached test split manifest."""
    model_path = model_dir / str(VIDEO_DEFAULTS["model_filename"])
    if not model_path.exists():
        raise FileNotFoundError(f"Trained video model not found: {model_path}. Run training/train_video.py first.")
    if not manifest_path.exists():
        raise DatasetNotReadyError(f"Video test manifest not found: {manifest_path}. Run training/train_video.py first.")

    manifest = pd.read_csv(manifest_path)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise DatasetNotReadyError("No test rows found in video splits_manifest.csv.")

    model = tf.keras.models.load_model(str(model_path))
    seq = create_video_sequence_loader(test_df, batch_size=batch_size, shuffle=False, augment=False)
    probs = model.predict(seq, verbose=0)

    metrics, _ = evaluate_predictions(
        y_true=test_df["label"].to_numpy(),
        probs=probs,
        df=test_df,
        results_dir=results_dir,
        prefix="video_test",
        title="Video Xception+LSTM Confusion Matrix (Test)",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test or predict with saved Xception+LSTM video model.")
    parser.add_argument("--video", type=Path, default=None, help="Optional single video path to classify.")
    parser.add_argument("--model-dir", type=Path, default=VIDEO_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=VIDEO_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--results-dir", type=Path, default=VIDEO_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.video is not None:
            output = predict_single_video(args.video, model_dir=args.model_dir)
        else:
            output = evaluate_test_split(args.model_dir, args.manifest, args.results_dir, args.batch_size)
        print(json.dumps(output, indent=2))
    except (FileNotFoundError, DatasetNotReadyError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

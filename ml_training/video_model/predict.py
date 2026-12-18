"""Inference script for predicting whether a video file is REAL or FAKE."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from video_model.extract_frames import DEFAULT_FRAME_COUNT, extract_uniform_frames  # noqa: E402
from video_model.preprocess import ID2LABEL  # noqa: E402

DEFAULT_MODEL_PATH = ML_ROOT / "saved_models" / "video_model" / "video_xception_lstm.keras"
DEFAULT_CONFIG_PATH = ML_ROOT / "saved_models" / "video_model" / "model_config.json"


def load_video_model(model_path: Path = DEFAULT_MODEL_PATH, config_path: Path = DEFAULT_CONFIG_PATH):
    """Load saved Keras video model and preprocessing metadata."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Trained video model not found: {model_path}")
    model = tf.keras.models.load_model(str(model_path))
    config = {"frame_count": DEFAULT_FRAME_COUNT, "frame_size": 128}
    if Path(config_path).exists():
        config.update(json.loads(Path(config_path).read_text(encoding="utf-8")))
    return model, config


def predict_video_path(
    video_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Dict[str, object]:
    """Predict REAL or FAKE on a local video file."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    model, config = load_video_model(model_path, config_path)
    frame_count = int(config.get("frame_count", DEFAULT_FRAME_COUNT))
    frame_size = int(config.get("frame_size", 128))

    frames = extract_uniform_frames(video_path, frame_count=frame_count, output_size=(frame_size, frame_size))
    if frames is None:
        raise ValueError(f"Could not decode frames from video: {video_path}")

    batch = np.expand_dims(frames.astype(np.float32), axis=0)
    batch = tf.keras.applications.xception.preprocess_input(batch)
    probs = model.predict(batch, verbose=0)[0]

    pred_id = int(np.argmax(probs))
    label = ID2LABEL[pred_id]
    return {
        "result": label,
        "confidence": float(probs[pred_id]),
        "probabilities": {
            "REAL": float(probs[0]),
            "FAKE": float(probs[1]),
        },
        "note": "Confidence reflects model score on training distribution, not proof of authenticity.",
    }


def predict_video_bytes(
    video_bytes: bytes,
    suffix: str = ".mp4",
    model_path: Path = DEFAULT_MODEL_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Dict[str, object]:
    """Predict REAL or FAKE from uploaded video bytes via a temporary file."""
    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = Path(tmp_file.name)
    try:
        tmp_file.write(video_bytes)
        tmp_file.close()
        return predict_video_path(tmp_path, model_path=model_path, config_path=config_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether a video is REAL or FAKE.")
    parser.add_argument("--video", type=Path, required=True, help="Path to input video file.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction = predict_video_path(args.video, model_path=args.model_path, config_path=args.config_path)
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()

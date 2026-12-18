"""Inference script for predicting whether an audio clip is REAL or FAKE."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict

import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from audio_model.evaluate import load_saved_audio_model  # noqa: E402
from audio_model.preprocess import (  # noqa: E402
    DEFAULT_DURATION_SEC,
    DEFAULT_SAMPLE_RATE,
    ID2LABEL,
    load_waveform,
    normalize_waveform,
    pad_or_crop_waveform,
)

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "audio_model"


def predict_audio_path(audio_path: Path, model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, object]:
    """Predict REAL or FAKE on a local audio file."""
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model, cfg, device = load_saved_audio_model(model_dir)
    sample_rate = int(cfg.get("sample_rate", DEFAULT_SAMPLE_RATE))
    duration_sec = float(cfg.get("duration_sec", DEFAULT_DURATION_SEC))
    num_samples = int(sample_rate * duration_sec)

    waveform = load_waveform(audio_path, target_sr=sample_rate)
    waveform = pad_or_crop_waveform(waveform, num_samples, random_crop=False)
    waveform = normalize_waveform(waveform).unsqueeze(0).to(device)  # [1, 1, T]

    with torch.no_grad():
        logits, _ = model(waveform)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    pred_id = int(probs.argmax())
    return {
        "result": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {
            "REAL": float(probs[0]),
            "FAKE": float(probs[1]),
        },
        "note": "Confidence reflects model score on training distribution, not proof of authenticity.",
    }


def predict_audio_bytes(
    audio_bytes: bytes,
    suffix: str = ".wav",
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> Dict[str, object]:
    """Predict REAL or FAKE from uploaded audio bytes safely on Windows."""
    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = Path(tmp_file.name)
    try:
        tmp_file.write(audio_bytes)
        tmp_file.close()
        return predict_audio_path(tmp_path, model_dir=model_dir)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether an audio file is REAL or FAKE.")
    parser.add_argument("--audio", type=Path, required=True, help="Path to input audio file.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction = predict_audio_path(args.audio, model_dir=args.model_dir)
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()

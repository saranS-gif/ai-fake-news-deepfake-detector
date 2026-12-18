"""Evaluate saved Wav2Vec2 audio model on test split or predict on a single audio clip."""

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
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Config

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import AUDIO_DEFAULTS, AUDIO_MODEL_DIR, AUDIO_RESULTS_DIR, ID2LABEL  # noqa: E402
from training.train_audio import BinaryWav2Vec2Classifier  # noqa: E402
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import (  # noqa: E402
    BinaryAudioDataset,
    DatasetNotReadyError,
    load_audio_waveform,
    normalize_waveform,
    pad_or_crop_waveform,
)


def _load_audio_bundle(model_dir: Path):
    cfg_path = model_dir / "model_config.json"
    weights_path = model_dir / str(AUDIO_DEFAULTS["weights_filename"])
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Trained audio model not found in {model_dir}. Run training/train_audio.py first.")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_cfg = Wav2Vec2Config(**cfg["wav2vec2_config"]) if "wav2vec2_config" in cfg else None
    model = BinaryWav2Vec2Classifier(
        model_name=cfg.get("model_name", str(AUDIO_DEFAULTS["backbone"])),
        embedding_dim=int(cfg.get("embedding_dim", AUDIO_DEFAULTS["embedding_dim"])),
        from_pretrained=(backbone_cfg is None),
        backbone_config=backbone_cfg,
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return model, cfg, device


def predict_single_audio(audio_path: Path, model_dir: Path = AUDIO_MODEL_DIR) -> dict:
    """Predict REAL or FAKE on a single audio file."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model, cfg, device = _load_audio_bundle(model_dir)
    sr = int(cfg.get("sample_rate", AUDIO_DEFAULTS["sample_rate"]))
    dur = float(cfg.get("duration_sec", AUDIO_DEFAULTS["duration_sec"]))

    waveform = load_audio_waveform(audio_path, target_sr=sr)
    waveform = pad_or_crop_waveform(waveform, int(sr * dur), random_crop=False)
    waveform = normalize_waveform(waveform).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, _ = model(waveform)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    pred_id = int(probs.argmax())
    return {
        "result": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {"REAL": float(probs[0]), "FAKE": float(probs[1])},
        "note": "Confidence reflects model score on training distribution, not proof of authenticity.",
    }


def evaluate_test_split(model_dir: Path, manifest_path: Path, results_dir: Path, batch_size: int = 8) -> dict:
    """Evaluate saved Wav2Vec2 model on test split (including EER)."""
    if not manifest_path.exists():
        raise DatasetNotReadyError(f"Audio test manifest not found: {manifest_path}. Run training/train_audio.py first.")

    manifest = pd.read_csv(manifest_path)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise DatasetNotReadyError("No test rows found in audio splits_manifest.csv.")

    model, cfg, device = _load_audio_bundle(model_dir)
    sr = int(cfg.get("sample_rate", AUDIO_DEFAULTS["sample_rate"]))
    dur = float(cfg.get("duration_sec", AUDIO_DEFAULTS["duration_sec"]))

    loader = DataLoader(BinaryAudioDataset(test_df, sample_rate=sr, duration_sec=dur, is_train=False), batch_size=batch_size, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(batch["audio"].to(device))
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())

    metrics, _ = evaluate_predictions(
        y_true=test_df["label"].to_numpy(),
        probs=np.concatenate(all_probs, axis=0),
        df=test_df,
        results_dir=results_dir,
        prefix="audio_test",
        title="Audio Wav2Vec2 Confusion Matrix (Test)",
        include_eer=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test or predict with saved Wav2Vec2 binary audio model.")
    parser.add_argument("--audio", type=Path, default=None, help="Optional single audio path to classify.")
    parser.add_argument("--model-dir", type=Path, default=AUDIO_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=AUDIO_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--results-dir", type=Path, default=AUDIO_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.audio is not None:
            output = predict_single_audio(args.audio, model_dir=args.model_dir)
        else:
            output = evaluate_test_split(args.model_dir, args.manifest, args.results_dir, args.batch_size)
        print(json.dumps(output, indent=2))
    except (FileNotFoundError, DatasetNotReadyError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

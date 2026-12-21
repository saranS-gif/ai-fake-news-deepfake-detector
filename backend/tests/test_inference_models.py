"""Real inference and preprocessing tests across News, Image, Audio, and Video models."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time

import pytest
import torch

from app.services import model_service
from tests.conftest import (
    make_synthetic_image_bytes,
    make_synthetic_mp4_bytes,
    make_synthetic_wav_bytes,
)


def _assert_valid_prediction(pred: dict, *, expected_labels=("REAL", "FAKE")):
    assert isinstance(pred, dict)
    assert pred["result"] in expected_labels
    assert isinstance(pred["confidence"], float)
    assert 0.0 <= pred["confidence"] <= 1.0
    assert isinstance(pred["message"], str) and len(pred["message"]) > 0


# ---------------------------------------------------------------------------
# 1. Fake News / Text Inference
# ---------------------------------------------------------------------------

def test_news_inference_real_fake_long_and_empty(sample_news_pair):
    t0 = time.perf_counter()
    real_pred = model_service.predict_news(
        title=sample_news_pair["real"]["title"],
        content=sample_news_pair["real"]["content"],
    )
    t_first = time.perf_counter() - t0
    _assert_valid_prediction(real_pred)

    t0 = time.perf_counter()
    fake_pred = model_service.predict_news(
        title=sample_news_pair["fake"]["title"],
        content=sample_news_pair["fake"]["content"],
    )
    t_second = time.perf_counter() - t0
    _assert_valid_prediction(fake_pred)

    assert real_pred["result"] == "REAL"
    assert fake_pred["result"] == "FAKE"

    # Extremely long input within 100k limit
    long_text = (sample_news_pair["real"]["content"] + " ") * 30
    long_text = long_text[:50000]
    long_pred = model_service.predict_text(long_text)
    _assert_valid_prediction(long_pred)

    # Empty / whitespace / URL-only -> CorruptMediaError
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_text("   ")
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_text("https://example.com/only-a-url")

    print(
        f"\n[NEWS] real=({real_pred['result']}, {real_pred['confidence']:.4f}, {t_first:.3f}s) "
        f"fake=({fake_pred['result']}, {fake_pred['confidence']:.4f}, {t_second:.3f}s)"
    )


# ---------------------------------------------------------------------------
# 2. Image Deepfake Inference
# ---------------------------------------------------------------------------

def test_image_inference_real_fake_formats_and_corrupt(sample_image_paths):
    t0 = time.perf_counter()
    real_pred = model_service.predict_image(sample_image_paths["real"].read_bytes())
    t_first = time.perf_counter() - t0
    _assert_valid_prediction(real_pred)

    t0 = time.perf_counter()
    fake_pred = model_service.predict_image(sample_image_paths["fake"].read_bytes())
    t_second = time.perf_counter() - t0
    _assert_valid_prediction(fake_pred)

    # Synthetic PNG & WEBP format compatibility
    _assert_valid_prediction(model_service.predict_image(make_synthetic_image_bytes("PNG", (64, 64))))
    _assert_valid_prediction(model_service.predict_image(make_synthetic_image_bytes("WEBP", (300, 300))))

    # Empty & corrupt inputs
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_image(b"")
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_image(b"\xff\xd8\xff\xe0corrupted-jpeg-payload")

    print(
        f"\n[IMAGE] real=({real_pred['result']}, {real_pred['confidence']:.4f}, {t_first:.3f}s) "
        f"fake=({fake_pred['result']}, {fake_pred['confidence']:.4f}, {t_second:.3f}s)"
    )


# ---------------------------------------------------------------------------
# 3. Audio Deepfake Inference
# ---------------------------------------------------------------------------

def test_audio_inference_real_fake_durations_and_corrupt(sample_audio_paths):
    t0 = time.perf_counter()
    real_pred = model_service.predict_audio(sample_audio_paths["real"].read_bytes(), suffix=".wav")
    t_first = time.perf_counter() - t0
    _assert_valid_prediction(real_pred)

    t0 = time.perf_counter()
    fake_pred = model_service.predict_audio(sample_audio_paths["fake"].read_bytes(), suffix=".wav")
    t_second = time.perf_counter() - t0
    _assert_valid_prediction(fake_pred)

    # Short (0.5s), Long (6.5s), and Stereo 44.1kHz resampling tests
    _assert_valid_prediction(model_service.predict_audio(make_synthetic_wav_bytes(0.5, 16000, 1), ".wav"))
    _assert_valid_prediction(model_service.predict_audio(make_synthetic_wav_bytes(6.5, 16000, 1), ".wav"))
    _assert_valid_prediction(model_service.predict_audio(make_synthetic_wav_bytes(1.5, 44100, 2), ".wav"))

    # Empty & corrupt audio
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_audio(b"", ".wav")
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_audio(b"RIFF0000WAVEcorrupt-bytes", ".wav")

    print(
        f"\n[AUDIO] real=({real_pred['result']}, {real_pred['confidence']:.4f}, {t_first:.3f}s) "
        f"fake=({fake_pred['result']}, {fake_pred['confidence']:.4f}, {t_second:.3f}s)"
    )


# ---------------------------------------------------------------------------
# 4. Video Deepfake Inference & Softmax Normalization Fix Verification
# ---------------------------------------------------------------------------

def test_video_probabilities_are_not_double_softmaxed():
    bundle = model_service._load_video_model()
    assert bundle["output_type"] == "probabilities"

    # Probabilities summing to 1.0 must remain un-squashed
    raw_probs = torch.tensor([0.90, 0.10], dtype=torch.float32)
    preserved = model_service._probabilities_from_output(raw_probs, output_type="probabilities")
    assert preserved == pytest.approx([0.90, 0.10], abs=1e-4)

    # Raw logits mode must still apply softmax
    raw_logits = torch.tensor([0.0, 2.0], dtype=torch.float32)
    softmaxed = model_service._probabilities_from_output(raw_logits, output_type="logits")
    assert softmaxed.sum() == pytest.approx(1.0, abs=1e-5)
    assert softmaxed[1] > 0.85


def test_video_inference_real_fake_resolutions_corrupt_and_temp_cleanup(sample_video_paths, tmp_path: Path):
    temp_dir = Path(tempfile.gettempdir())
    before_tmp = {p.name for p in temp_dir.glob("tmp*.mp4")}

    t0 = time.perf_counter()
    real_pred = model_service.predict_video(sample_video_paths["real"].read_bytes(), suffix=".mp4")
    t_first = time.perf_counter() - t0
    _assert_valid_prediction(real_pred)

    t0 = time.perf_counter()
    fake_pred = model_service.predict_video(sample_video_paths["fake"].read_bytes(), suffix=".mp4")
    t_second = time.perf_counter() - t0
    _assert_valid_prediction(fake_pred)

    # Synthetic MP4s with different frame counts & resolutions (short/small vs longer/larger)
    short_mp4 = make_synthetic_mp4_bytes(tmp_path, frame_count=4, width=64, height=64)
    _assert_valid_prediction(model_service.predict_video(short_mp4, suffix=".mp4"))

    tall_mp4 = make_synthetic_mp4_bytes(tmp_path, frame_count=18, width=320, height=240)
    _assert_valid_prediction(model_service.predict_video(tall_mp4, suffix=".mp4"))

    # Empty & corrupt videos
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_video(b"", ".mp4")
    with pytest.raises(model_service.CorruptMediaError):
        model_service.predict_video(b"not-a-valid-mp4-stream", ".mp4")

    after_tmp = {p.name for p in temp_dir.glob("tmp*.mp4")}
    assert after_tmp == before_tmp, f"Leaked temp video files: {after_tmp - before_tmp}"

    print(
        f"\n[VIDEO] real=({real_pred['result']}, {real_pred['confidence']:.4f}, {t_first:.3f}s) "
        f"fake=({fake_pred['result']}, {fake_pred['confidence']:.4f}, {t_second:.3f}s)"
    )

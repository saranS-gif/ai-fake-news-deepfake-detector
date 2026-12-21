"""Shared fixtures for end-to-end ML model and FastAPI backend tests."""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import struct
import sys
import wave

import cv2
import numpy as np
from PIL import Image
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
DATASETS_DIR = PROJECT_ROOT / "ml_training" / "datasets"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Isolate TensorFlow/Matplotlib caches to temp dir during test runs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _first_file(directory: Path) -> Path:
    files = sorted(p for p in directory.iterdir() if p.is_file())
    if not files:
        pytest.skip(f"No sample files available in {directory}")
    return files[0]


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_news_pair() -> dict[str, dict[str, str]]:
    true_csv = DATASETS_DIR / "news" / "True.csv"
    fake_csv = DATASETS_DIR / "news" / "Fake.csv"
    if not true_csv.exists() or not fake_csv.exists():
        pytest.skip("News CSV dataset files not found")

    with true_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        true_row = next(csv.DictReader(handle))
    with fake_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        fake_row = next(csv.DictReader(handle))

    return {
        "real": {"title": true_row["title"], "content": true_row["text"]},
        "fake": {"title": fake_row["title"], "content": fake_row["text"]},
    }


@pytest.fixture(scope="session")
def sample_image_paths() -> dict[str, Path]:
    real_dir = DATASETS_DIR / "image" / "Test" / "Real"
    fake_dir = DATASETS_DIR / "image" / "Test" / "Fake"
    if not real_dir.exists() or not fake_dir.exists():
        pytest.skip("Image test dataset directories not found")
    return {"real": _first_file(real_dir), "fake": _first_file(fake_dir)}


@pytest.fixture(scope="session")
def sample_audio_paths() -> dict[str, Path]:
    real_dir = DATASETS_DIR / "audio" / "real"
    fake_dir = DATASETS_DIR / "audio" / "fake"
    if not real_dir.exists() or not fake_dir.exists():
        pytest.skip("Audio dataset directories not found")
    return {"real": _first_file(real_dir), "fake": _first_file(fake_dir)}


@pytest.fixture(scope="session")
def sample_video_paths() -> dict[str, Path]:
    real_dir = DATASETS_DIR / "video" / "real"
    fake_dir = DATASETS_DIR / "video" / "fake"
    if not real_dir.exists() or not fake_dir.exists():
        pytest.skip("Video dataset directories not found")
    return {"real": _first_file(real_dir), "fake": _first_file(fake_dir)}


def make_synthetic_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (128, 128)) -> bytes:
    arr = np.random.default_rng(42).integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def make_synthetic_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000, channels: int = 1) -> bytes:
    num_frames = max(1, int(duration_sec * sample_rate))
    t = np.linspace(0, duration_sec, num_frames, endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)
    if channels > 1:
        interleaved = np.column_stack([tone for _ in range(channels)]).reshape(-1)
    else:
        interleaved = tone

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(interleaved)}h", *interleaved.tolist()))
    return buf.getvalue()


def make_synthetic_mp4_bytes(tmp_path: Path, frame_count: int = 12, width: int = 160, height: int = 120) -> bytes:
    out_path = tmp_path / f"synth_{frame_count}_{width}x{height}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV mp4v VideoWriter codec is unavailable in this environment")
    rng = np.random.default_rng(7)
    try:
        for _ in range(frame_count):
            frame = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    data = out_path.read_bytes()
    out_path.unlink(missing_ok=True)
    return data

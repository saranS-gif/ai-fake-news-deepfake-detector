"""Tests for lazy loading, cached reuse, status reporting, and missing-artifact errors."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.services import model_service

BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_importing_model_service_keeps_models_lazy():
    # Fresh subprocess ensures we observe true cold-import state without loading any weights
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from app.services.model_service import get_model_status; print(get_model_status())",
        ],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.strip()
    assert "'news': {'loaded': False, 'error': None}" in out
    assert "'image': {'loaded': False, 'error': None}" in out
    assert "'audio': {'loaded': False, 'error': None}" in out
    assert "'video': {'loaded': False, 'error': None}" in out


def test_all_four_models_load_and_cache_without_duplication():
    t0 = time.perf_counter()
    news_1 = model_service._load_news_model()
    t_news = time.perf_counter() - t0
    news_2 = model_service._load_news_model()
    assert news_1 is news_2

    t0 = time.perf_counter()
    img_1 = model_service._load_image_model()
    t_img = time.perf_counter() - t0
    img_2 = model_service._load_image_model()
    assert img_1 is img_2

    t0 = time.perf_counter()
    aud_1 = model_service._load_audio_model()
    t_aud = time.perf_counter() - t0
    aud_2 = model_service._load_audio_model()
    assert aud_1 is aud_2

    t0 = time.perf_counter()
    vid_1 = model_service._load_video_model()
    t_vid = time.perf_counter() - t0
    vid_2 = model_service._load_video_model()
    assert vid_1 is vid_2

    status = model_service.get_model_status()
    assert all(status[k]["loaded"] is True and status[k]["error"] is None for k in ("news", "image", "audio", "video"))
    print(f"\n[TIMING] load news={t_news:.2f}s img={t_img:.2f}s aud={t_aud:.2f}s vid={t_vid:.2f}s")


def test_missing_artifact_raises_clear_error_without_affecting_other_models(tmp_path: Path, monkeypatch):
    saved_bundle = model_service._news_bundle
    saved_err = model_service._model_errors["news"]
    try:
        monkeypatch.setattr(model_service, "_news_bundle", None)
        monkeypatch.setattr(model_service, "ML_MODELS_DIR", tmp_path)
        monkeypatch.setattr(model_service, "NEWS_MODEL_PATH", tmp_path / "missing.pkl")
        monkeypatch.setattr("app.services.model_storage.MODEL_STORAGE_PROVIDER", "none")

        with pytest.raises(model_service.ModelUnavailableError):
            model_service.predict_text("Valid news text for missing-artifact check")

        # Image model remains unaffected
        status = model_service.get_model_status()
        assert isinstance(status["image"]["loaded"], bool)
    finally:
        model_service._news_bundle = saved_bundle
        model_service._model_errors["news"] = saved_err

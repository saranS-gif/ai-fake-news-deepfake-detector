"""FastAPI endpoint integration tests using real ML models and isolated DB persistence stubs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.api import auth_routes, history_routes, text_routes
from app.main import app
from app.services import model_service
from app.utils import helpers


@pytest.fixture()
def isolated_api_client(monkeypatch):
    """TestClient with real ML inference, stubbed auth/storage so live Supabase stays clean."""
    fake_store: list[dict[str, Any]] = []

    def fake_upload(user_id: str, file_name: str, file_data: bytes, detection_type: str) -> dict[str, str]:
        return {
            "storage_path": f"uploads/{user_id}/{detection_type}/{file_name}",
            "file_url": f"https://example.supabase.local/storage/{detection_type}/{file_name}",
        }

    def fake_save_result(payload: dict[str, Any]) -> dict[str, Any]:
        saved = dict(payload)
        saved["result_id"] = str(len(fake_store) + 1)
        saved["created_at"] = saved.get("created_at") or datetime.now(timezone.utc)
        fake_store.insert(0, saved)
        return saved

    def fake_get_history(user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        return [r for r in fake_store if (r.get("user_id") or r.get("firebase_uid")) == user_id][:limit]

    def fake_get_result(result_id: str):
        for r in fake_store:
            if r.get("result_id") == result_id:
                return r
        return None

    monkeypatch.setattr(helpers, "upload_file", fake_upload)
    monkeypatch.setattr(helpers, "save_detection_result", fake_save_result)
    monkeypatch.setattr(helpers, "save_detection_history_firestore", lambda **kwargs: None)
    monkeypatch.setattr(text_routes, "save_detection_result", fake_save_result)
    monkeypatch.setattr(text_routes, "save_detection_history_firestore", lambda **kwargs: None)
    monkeypatch.setattr(history_routes, "get_user_history", fake_get_history)
    monkeypatch.setattr(history_routes, "get_detection_result", fake_get_result)

    app.dependency_overrides[auth_routes.get_current_user] = lambda: {
        "uid": "pytest_user_001",
        "email": "pytest@example.com",
    }
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(auth_routes.get_current_user, None)


def test_health_and_home_endpoints():
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "message" in r_home.json()

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "success"
        assert set(body["models_loaded"].keys()) == {"news", "image", "audio", "video"}
        assert isinstance(body["all_models_ready"], bool)


def test_auth_required_without_override():
    saved_overrides = dict(app.dependency_overrides)
    app.dependency_overrides.clear()
    try:
        with TestClient(app) as client:
            for endpoint in ("/api/detect/news", "/api/detect/text"):
                r = client.post(endpoint, json={"text": "Sample news sentence for auth check"})
                assert r.status_code == 401
                assert r.json()["success"] is False
            r_hist = client.get("/api/history/someone")
            assert r_hist.status_code == 401
    finally:
        app.dependency_overrides = saved_overrides


def test_end_to_end_endpoints_with_real_models(
    isolated_api_client: TestClient,
    sample_news_pair,
    sample_image_paths,
    sample_audio_paths,
    sample_video_paths,
):
    client = isolated_api_client

    # 1. News & Text
    r_news = client.post("/api/detect/news", json=sample_news_pair["real"])
    assert r_news.status_code == 200
    d_news = r_news.json()
    assert d_news["success"] is True
    assert d_news["detection_type"] == "news"
    assert d_news["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= d_news["confidence"] <= 1.0

    r_text = client.post("/api/detect/text", json={"text": sample_news_pair["fake"]["content"]})
    assert r_text.status_code == 200
    assert r_text.json()["detection_type"] == "text"

    # Empty & over-limit payloads -> 422
    assert client.post("/api/detect/news", json={"text": "   "}).status_code == 422
    assert client.post("/api/detect/news", json={"text": "x" * 100001}).status_code == 422

    # 2. Image
    r_img = client.post(
        "/api/detect/image",
        files={"file": (sample_image_paths["real"].name, sample_image_paths["real"].read_bytes(), "image/jpeg")},
    )
    assert r_img.status_code == 200
    d_img = r_img.json()
    assert d_img["detection_type"] == "image"
    assert d_img["prediction"] in {"REAL", "FAKE"}
    assert d_img["file_name"] == sample_image_paths["real"].name
    assert d_img["file_url"] is not None

    # Unsupported & corrupt image
    assert client.post("/api/detect/image", files={"file": ("bad.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/api/detect/image", files={"file": ("bad.jpg", b"corrupt", "image/jpeg")}).status_code == 400
    assert client.post("/api/detect/image", files={"file": ("empty.jpg", b"", "image/jpeg")}).status_code == 400

    # 3. Audio
    r_aud = client.post(
        "/api/detect/audio",
        files={"file": (sample_audio_paths["fake"].name, sample_audio_paths["fake"].read_bytes(), "audio/wav")},
    )
    assert r_aud.status_code == 200
    assert r_aud.json()["detection_type"] == "audio"
    assert client.post("/api/detect/audio", files={"file": ("bad.flac", b"abc", "audio/flac")}).status_code == 415
    assert client.post("/api/detect/audio", files={"file": ("bad.wav", b"corrupt", "audio/wav")}).status_code == 400

    # 4. Video
    r_vid = client.post(
        "/api/detect/video",
        files={"file": (sample_video_paths["fake"].name, sample_video_paths["fake"].read_bytes(), "video/mp4")},
    )
    assert r_vid.status_code == 200
    d_vid = r_vid.json()
    assert d_vid["detection_type"] == "video"
    assert 0.0 <= d_vid["confidence"] <= 1.0
    assert client.post("/api/detect/video", files={"file": ("bad.avi", b"abc", "video/x-msvideo")}).status_code == 415
    assert client.post("/api/detect/video", files={"file": ("bad.mp4", b"corrupt", "video/mp4")}).status_code == 400

    # 5. History, Cross-user 403, and Single Result Lookup
    r_hist = client.get("/api/history/pytest_user_001")
    assert r_hist.status_code == 200
    assert len(r_hist.json()["results"]) == 5

    assert client.get("/api/history/another_user_999").status_code == 403
    assert client.get(f"/api/result/{d_img['result_id']}").status_code == 200
    assert client.get("/api/result/999999").status_code == 404


def test_model_failure_returns_503_without_leaking_secrets(isolated_api_client: TestClient, monkeypatch):
    monkeypatch.setattr(text_routes, "predict_news", lambda **kw: (_ for _ in ()).throw(model_service.ModelUnavailableError("Artifact missing")))
    r = isolated_api_client.post("/api/detect/news", json={"text": "Sample news headline and body"})
    assert r.status_code == 503
    body = r.json()
    assert body["success"] is False
    assert "firebase" not in body["error"].lower() and "service_role" not in body["error"].lower()


def test_concurrent_requests_succeed(isolated_api_client: TestClient, sample_news_pair, sample_image_paths):
    img_bytes = sample_image_paths["real"].read_bytes()
    img_name = sample_image_paths["real"].name

    def call_news():
        return isolated_api_client.post("/api/detect/news", json=sample_news_pair["real"]).status_code

    def call_image():
        return isolated_api_client.post("/api/detect/image", files={"file": (img_name, img_bytes, "image/jpeg")}).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(call_news), pool.submit(call_image), pool.submit(call_news), pool.submit(call_image)]
        statuses = [f.result() for f in futures]
    assert statuses == [200, 200, 200, 200]

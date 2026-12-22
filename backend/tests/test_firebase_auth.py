"""Regression tests for Firebase ID-token verification, error handling, and authenticated News detection."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from typing import Any

from fastapi.testclient import TestClient
from firebase_admin import auth as firebase_admin_auth
import pytest

from app import config
from app.api import auth_routes, text_routes
from app.main import app
from app.services import firebase_service


@pytest.fixture()
def auth_client(monkeypatch):
    """TestClient with real routes/auth middleware, mocked Firebase Admin verifier & DB persistence."""
    saved_overrides = dict(app.dependency_overrides)
    app.dependency_overrides.clear()

    fake_app = type("FakeFirebaseApp", (), {"project_id": "ai-fake-detection-a56a1"})()
    monkeypatch.setattr(auth_routes, "initialize_firebase", lambda: fake_app)
    monkeypatch.setattr(auth_routes, "_sync_user_profile_cached", lambda *a, **kw: None)

    saved_records: list[dict[str, Any]] = []

    def fake_save_result(payload: dict[str, Any]) -> dict[str, Any]:
        record = dict(payload)
        record["result_id"] = str(len(saved_records) + 1)
        record["created_at"] = record.get("created_at") or datetime.now(timezone.utc)
        saved_records.append(record)
        return record

    monkeypatch.setattr(text_routes, "save_detection_result", fake_save_result)
    monkeypatch.setattr(text_routes, "save_detection_history_firestore", lambda **kw: None)

    try:
        with TestClient(app) as client:
            yield client, saved_records
    finally:
        app.dependency_overrides = saved_overrides


def test_missing_and_malformed_bearer_headers_return_401(auth_client):
    client, _ = auth_client

    r_missing = client.post(
        "/api/detect/news",
        json={"title": "Sample", "content": "Valid article text for auth test"},
    )
    assert r_missing.status_code == 401
    assert r_missing.json() == {"success": False, "error": "Firebase bearer token is required"}

    r_scheme = client.post(
        "/api/detect/news",
        headers={"Authorization": "Basic abc123"},
        json={"title": "Sample", "content": "Valid article text for auth test"},
    )
    assert r_scheme.status_code == 401
    assert r_scheme.json() == {"success": False, "error": "Firebase bearer token is required"}

    r_blank = client.post(
        "/api/detect/news",
        headers={"Authorization": "Bearer    "},
        json={"title": "Sample", "content": "Valid article text for auth test"},
    )
    assert r_blank.status_code == 401
    assert r_blank.json() == {"success": False, "error": "Firebase bearer token is required"}


def test_invalid_expired_revoked_and_disabled_tokens_return_401(auth_client, monkeypatch):
    client, _ = auth_client

    monkeypatch.setattr(
        auth_routes.auth,
        "verify_id_token",
        lambda *a, **kw: (_ for _ in ()).throw(
            firebase_admin_auth.InvalidIdTokenError('incorrect "aud" claim')
        ),
    )
    r_invalid = client.post("/api/auth/verify", json={"id_token": "not.a.real.jwt"})
    assert r_invalid.status_code == 401
    assert r_invalid.json() == {"success": False, "error": "Invalid or expired Firebase ID token"}

    monkeypatch.setattr(
        auth_routes.auth,
        "verify_id_token",
        lambda *a, **kw: (_ for _ in ()).throw(
            firebase_admin_auth.ExpiredIdTokenError("Token expired", cause=None)
        ),
    )
    r_expired = client.post(
        "/api/detect/news",
        headers={"Authorization": "Bearer expired.jwt.token"},
        json={"title": "Sample", "content": "Valid article text for expired token check"},
    )
    assert r_expired.status_code == 401
    assert r_expired.json() == {"success": False, "error": "Invalid or expired Firebase ID token"}

    monkeypatch.setattr(
        auth_routes.auth,
        "verify_id_token",
        lambda *a, **kw: (_ for _ in ()).throw(
            firebase_admin_auth.RevokedIdTokenError("Token revoked")
        ),
    )
    r_revoked = client.get(
        "/api/auth/verify",
        headers={"Authorization": "Bearer revoked.jwt.token"},
    )
    assert r_revoked.status_code == 401

    monkeypatch.setattr(
        auth_routes.auth,
        "verify_id_token",
        lambda *a, **kw: (_ for _ in ()).throw(
            firebase_admin_auth.UserDisabledError("User disabled")
        ),
    )
    r_disabled = client.get(
        "/api/auth/verify",
        headers={"Authorization": "Bearer disabled.jwt.token"},
    )
    assert r_disabled.status_code == 401
    assert "disabled" in r_disabled.json()["error"].lower()


def test_whitespace_verify_token_and_missing_project_id_errors(auth_client, monkeypatch):
    client, _ = auth_client

    r_blank = client.post("/api/auth/verify", json={"id_token": "   "})
    assert r_blank.status_code == 401

    monkeypatch.setattr(
        auth_routes.auth,
        "verify_id_token",
        lambda *a, **kw: (_ for _ in ()).throw(
            ValueError("Failed to ascertain project ID from the credential or the environment.")
        ),
    )
    r_misconfig = client.post("/api/auth/verify", json={"id_token": "some.jwt.token"})
    assert r_misconfig.status_code == 503
    assert "not properly configured" in r_misconfig.json()["error"].lower()


def test_valid_firebase_token_verifies_and_runs_news_prediction(auth_client, monkeypatch):
    client, saved_records = auth_client
    captured_calls: list[dict[str, Any]] = []

    def fake_verify(token: str, check_revoked: bool = False, clock_skew_seconds: int = 0):
        captured_calls.append(
            {
                "token": token,
                "check_revoked": check_revoked,
                "clock_skew_seconds": clock_skew_seconds,
            }
        )
        return {
            "uid": "uid_test_123",
            "email": "verifier@example.com",
            "name": "Test User",
        }

    monkeypatch.setattr(auth_routes.auth, "verify_id_token", fake_verify)

    r_verify = client.post("/api/auth/verify", json={"id_token": "  valid.firebase.jwt  "})
    assert r_verify.status_code == 200
    assert r_verify.json() == {
        "success": True,
        "user_id": "uid_test_123",
        "email": "verifier@example.com",
    }

    r_news = client.post(
        "/api/detect/news",
        headers={"Authorization": "Bearer valid.firebase.jwt"},
        json={
            "title": "Scientists discover a new planet",
            "content": (
                "Researchers announce a new discovery and are conducting further studies "
                "to verify the findings."
            ),
        },
    )
    assert r_news.status_code == 200
    body = r_news.json()
    assert body["success"] is True
    assert body["detection_type"] == "news"
    assert body["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(saved_records) == 1
    assert saved_records[0]["user_id"] == "uid_test_123"
    assert all(call["token"] == "valid.firebase.jwt" and call["check_revoked"] is True for call in captured_calls)


def test_clean_env_and_service_account_json_parsing(monkeypatch):
    monkeypatch.setenv("FIREBASE_PROJECT_ID", ' "ai-fake-detection-a56a1" ')
    assert config._clean_env("FIREBASE_PROJECT_ID") == "ai-fake-detection-a56a1"

    sample = {
        "type": "service_account",
        "project_id": "ai-fake-detection-a56a1",
        "private_key": "line1\\nline2",
    }
    parsed_raw = firebase_service._parse_service_account_json(json.dumps(sample))
    assert parsed_raw["private_key"] == "line1\nline2"

    b64_payload = base64.b64encode(json.dumps(sample).encode("utf-8")).decode("ascii")
    parsed_b64 = firebase_service._parse_service_account_json(b64_payload)
    assert parsed_b64["project_id"] == "ai-fake-detection-a56a1"
    assert parsed_b64["private_key"] == "line1\nline2"

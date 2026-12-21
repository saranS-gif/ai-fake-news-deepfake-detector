"""Model artifact availability, external storage, and deployment configuration tests."""

from __future__ import annotations

from pathlib import Path

from app.config import ML_MODELS_DIR
from app.services.model_storage import (
    REQUIRED_MODEL_FILES,
    ensure_model_available,
    find_missing_model_files,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_all_required_model_artifacts_exist():
    assert ML_MODELS_DIR.exists(), f"ML_MODELS_DIR does not exist: {ML_MODELS_DIR}"
    missing = find_missing_model_files(ML_MODELS_DIR)
    assert missing == [], f"Missing model files: {missing}"

    for rel in REQUIRED_MODEL_FILES:
        path = ML_MODELS_DIR / rel
        assert path.is_file()
        assert path.stat().st_size > 0, f"Artifact is empty: {path}"


def test_model_storage_handles_missing_and_unknown_gracefully(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.services.model_storage.MODEL_STORAGE_PROVIDER", "none")

    missing_res = ensure_model_available("news", models_dir=tmp_path)
    assert missing_res["status"] == "missing"
    assert "news_model/tfidf_logreg_pipeline.pkl" in missing_res["missing"]

    unknown_res = ensure_model_available("unknown_modality", models_dir=tmp_path)
    assert unknown_res["status"] == "error"
    assert "Unknown model" in unknown_res["error"]


def test_model_storage_treats_zero_byte_files_as_missing(tmp_path: Path):
    empty_file = tmp_path / "news_model" / "tfidf_logreg_pipeline.pkl"
    empty_file.parent.mkdir(parents=True, exist_ok=True)
    empty_file.write_bytes(b"")
    missing = find_missing_model_files(tmp_path)
    assert "news_model/tfidf_logreg_pipeline.pkl" in missing


def test_model_storage_retries_transient_hf_error_and_recovers(tmp_path: Path, monkeypatch):
    calls = {"count": 0}

    def fake_snapshot_download(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ConnectionError("Transient network hiccup")
        local_dir = Path(kwargs["local_dir"])
        for rel in kwargs["allow_patterns"]:
            target = local_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"valid-bytes")

    monkeypatch.setattr("app.services.model_storage.MODEL_STORAGE_PROVIDER", "huggingface")
    monkeypatch.setattr("app.services.model_storage.HF_MODEL_REPO_ID", "example-org/private-models")
    monkeypatch.setattr("app.services.model_storage.MODEL_DOWNLOAD_MAX_RETRIES", 2)
    monkeypatch.setattr("app.services.model_storage.MODEL_DOWNLOAD_RETRY_DELAY", 0.0)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    result = ensure_model_available("news", models_dir=tmp_path)
    assert result["status"] == "ready"
    assert calls["count"] == 2


def test_no_hardcoded_windows_paths_in_backend_app():
    checked = [
        BACKEND_DIR / "app" / "config.py",
        BACKEND_DIR / "app" / "main.py",
        BACKEND_DIR / "app" / "services" / "model_service.py",
        BACKEND_DIR / "app" / "services" / "model_storage.py",
        BACKEND_DIR / "app" / "services" / "firebase_service.py",
    ]
    for file_path in checked:
        text = file_path.read_text(encoding="utf-8")
        assert "C:\\" not in text and "OneDrive" not in text, (
            f"Hardcoded local Windows path found in {file_path}"
        )

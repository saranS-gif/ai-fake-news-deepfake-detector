"""Ensure trained ML model artifacts exist in ML_MODELS_DIR, fetching from private external storage if configured."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from threading import Lock
from typing import Any

from app.config import (
    AUTO_DOWNLOAD_MODELS,
    HF_MODEL_REPO_ID,
    HF_MODEL_REVISION,
    HF_TOKEN,
    ML_MODELS_DIR,
    MODEL_STORAGE_PROVIDER,
    SUPABASE_MODELS_BUCKET,
    SUPABASE_MODELS_PREFIX,
)

logger = logging.getLogger(__name__)
_sync_lock = Lock()

REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "news_model/tfidf_logreg_pipeline.pkl",
    "news_model/model_config.json",
    "image_model/config.json",
    "image_model/model.safetensors",
    "image_model/preprocessor_config.json",
    "audio_model/best_model.pt",
    "audio_model/model_config.json",
    "video_model/video_xception_lstm.keras",
    "video_model/model_config.json",
)


def find_missing_model_files(models_dir: Path = ML_MODELS_DIR) -> list[str]:
    """Return relative paths of required model files not yet present in `models_dir`."""
    return [rel for rel in REQUIRED_MODEL_FILES if not (models_dir / rel).exists()]


def _download_from_huggingface(models_dir: Path, missing_files: list[str]) -> list[str]:
    if not HF_MODEL_REPO_ID:
        raise RuntimeError("MODEL_STORAGE_PROVIDER=huggingface requires HF_MODEL_REPO_ID to be configured")

    from huggingface_hub import snapshot_download

    models_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Downloading %d missing ML model file(s) from Hugging Face repo '%s' (revision '%s') into %s",
        len(missing_files),
        HF_MODEL_REPO_ID,
        HF_MODEL_REVISION,
        models_dir,
    )
    snapshot_download(
        repo_id=HF_MODEL_REPO_ID,
        repo_type="model",
        revision=HF_MODEL_REVISION,
        local_dir=str(models_dir),
        token=HF_TOKEN,
        allow_patterns=list(missing_files),
    )
    return find_missing_model_files(models_dir)


def _download_from_supabase(models_dir: Path, missing_files: list[str]) -> list[str]:
    if not SUPABASE_MODELS_BUCKET:
        raise RuntimeError("MODEL_STORAGE_PROVIDER=supabase requires SUPABASE_MODELS_BUCKET to be configured")

    from app.services.supabase_service import _get_client

    client = _get_client()
    for rel_path in missing_files:
        remote_path = f"{SUPABASE_MODELS_PREFIX}/{rel_path}" if SUPABASE_MODELS_PREFIX else rel_path
        dest_path = models_dir / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Downloading '%s' from Supabase bucket '%s' -> %s",
            remote_path,
            SUPABASE_MODELS_BUCKET,
            dest_path,
        )
        data = client.storage.from_(SUPABASE_MODELS_BUCKET).download(remote_path)
        if not data:
            raise RuntimeError(f"Empty response downloading '{remote_path}' from bucket '{SUPABASE_MODELS_BUCKET}'")

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".dl_", suffix=".part", dir=str(dest_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with open(tmp_fd, "wb") as handle:
                handle.write(data)
            tmp_path.replace(dest_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return find_missing_model_files(models_dir)


def ensure_models_available(models_dir: Path = ML_MODELS_DIR) -> dict[str, Any]:
    """Verify local model artifacts and fetch missing weights if external storage is configured."""
    missing = find_missing_model_files(models_dir)
    if not missing:
        return {"status": "ready", "provider": "local", "missing": []}

    if not AUTO_DOWNLOAD_MODELS or MODEL_STORAGE_PROVIDER in {"", "none"}:
        logger.warning(
            "Missing %d model file(s) in %s (%s). External model download is disabled (MODEL_STORAGE_PROVIDER=%s).",
            len(missing),
            models_dir,
            missing,
            MODEL_STORAGE_PROVIDER,
        )
        return {"status": "missing", "provider": MODEL_STORAGE_PROVIDER, "missing": missing}

    with _sync_lock:
        missing = find_missing_model_files(models_dir)
        if not missing:
            return {"status": "ready", "provider": "local", "missing": []}

        try:
            if MODEL_STORAGE_PROVIDER == "huggingface":
                remaining = _download_from_huggingface(models_dir, missing)
            elif MODEL_STORAGE_PROVIDER == "supabase":
                remaining = _download_from_supabase(models_dir, missing)
            else:
                raise RuntimeError(
                    f"Unsupported MODEL_STORAGE_PROVIDER='{MODEL_STORAGE_PROVIDER}'. Expected 'none', 'huggingface', or 'supabase'."
                )
            return {
                "status": "ready" if not remaining else "incomplete",
                "provider": MODEL_STORAGE_PROVIDER,
                "missing": remaining,
            }
        except Exception as exc:
            logger.exception("External ML model download failed (%s): %s", MODEL_STORAGE_PROVIDER, exc)
            return {
                "status": "error",
                "provider": MODEL_STORAGE_PROVIDER,
                "missing": find_missing_model_files(models_dir),
                "error": str(exc),
            }

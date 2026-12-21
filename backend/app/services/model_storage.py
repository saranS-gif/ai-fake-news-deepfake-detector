"""Ensure trained ML model artifacts exist, downloading only requested models when needed."""

from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Any

from app.config import (
    AUTO_DOWNLOAD_MODELS,
    HF_MODEL_REPO_ID,
    HF_MODEL_REVISION,
    HF_TOKEN,
    ML_MODELS_DIR,
    MODEL_DOWNLOAD_MAX_RETRIES,
    MODEL_DOWNLOAD_RETRY_DELAY,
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

MODEL_FILE_GROUPS: dict[str, tuple[str, ...]] = {
    "news": (
        "news_model/tfidf_logreg_pipeline.pkl",
        "news_model/model_config.json",
    ),
    "image": (
        "image_model/config.json",
        "image_model/model.safetensors",
        "image_model/preprocessor_config.json",
    ),
    "audio": (
        "audio_model/best_model.pt",
        "audio_model/model_config.json",
    ),
    "video": (
        "video_model/video_xception_lstm.keras",
        "video_model/model_config.json",
    ),
}


def _is_valid_artifact(path: Path) -> bool:
    """Verify an artifact exists and is non-empty (rejects 0-byte interrupted files)."""
    return path.is_file() and path.stat().st_size > 0


def find_missing_model_files(models_dir: Path = ML_MODELS_DIR) -> list[str]:
    """Return all required model files that are missing or empty locally."""
    return [
        rel_path
        for rel_path in REQUIRED_MODEL_FILES
        if not _is_valid_artifact(models_dir / rel_path)
    ]


def find_missing_files(
    required_files: tuple[str, ...] | list[str],
    models_dir: Path = ML_MODELS_DIR,
) -> list[str]:
    """Return only the requested files that are missing or empty locally."""
    return [
        rel_path
        for rel_path in required_files
        if not _is_valid_artifact(models_dir / rel_path)
    ]


def _cleanup_empty_targets(models_dir: Path, files: list[str]) -> None:
    """Remove 0-byte placeholder/partial files before retrying downloads."""
    for rel_path in files:
        target = models_dir / rel_path
        if target.is_file() and target.stat().st_size == 0:
            target.unlink(missing_ok=True)


def _is_non_retryable_hf_error(exc: Exception) -> bool:
    """Avoid retrying authentication/permission/missing-repo errors."""
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code in {401, 403, 404}:
        return True
    name = exc.__class__.__name__
    return name in {"RepositoryNotFoundError", "GatedRepoError", "RevisionNotFoundError"}


def _download_from_huggingface(
    models_dir: Path,
    missing_files: list[str],
) -> list[str]:
    if not HF_MODEL_REPO_ID:
        raise RuntimeError(
            "MODEL_STORAGE_PROVIDER=huggingface requires "
            "HF_MODEL_REPO_ID to be configured"
        )

    from huggingface_hub import snapshot_download

    models_dir.mkdir(parents=True, exist_ok=True)

    last_exc: Exception | None = None
    for attempt in range(1, MODEL_DOWNLOAD_MAX_RETRIES + 1):
        pending = find_missing_files(missing_files, models_dir)
        if not pending:
            return []
        _cleanup_empty_targets(models_dir, pending)

        logger.info(
            "Downloading %d requested model file(s) from Hugging Face repo '%s' "
            "(revision '%s', attempt %d/%d)",
            len(pending),
            HF_MODEL_REPO_ID,
            HF_MODEL_REVISION,
            attempt,
            MODEL_DOWNLOAD_MAX_RETRIES,
        )

        try:
            snapshot_download(
                repo_id=HF_MODEL_REPO_ID,
                repo_type="model",
                revision=HF_MODEL_REVISION,
                local_dir=str(models_dir),
                token=HF_TOKEN,
                allow_patterns=pending,
            )
            return find_missing_files(missing_files, models_dir)
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_hf_error(exc) or attempt >= MODEL_DOWNLOAD_MAX_RETRIES:
                raise
            delay = MODEL_DOWNLOAD_RETRY_DELAY * attempt
            logger.warning(
                "Hugging Face download attempt %d/%d failed (%s); retrying in %.1fs...",
                attempt,
                MODEL_DOWNLOAD_MAX_RETRIES,
                exc.__class__.__name__,
                delay,
            )
            if delay > 0:
                time.sleep(delay)

    if last_exc is not None:
        raise last_exc
    return find_missing_files(missing_files, models_dir)


def _download_from_supabase(
    models_dir: Path,
    missing_files: list[str],
) -> list[str]:
    if not SUPABASE_MODELS_BUCKET:
        raise RuntimeError(
            "MODEL_STORAGE_PROVIDER=supabase requires "
            "SUPABASE_MODELS_BUCKET to be configured"
        )

    from app.services.supabase_service import _get_client

    client = _get_client()

    for rel_path in missing_files:
        remote_path = (
            f"{SUPABASE_MODELS_PREFIX}/{rel_path}"
            if SUPABASE_MODELS_PREFIX
            else rel_path
        )

        dest_path = models_dir / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        _cleanup_empty_targets(models_dir, [rel_path])

        for attempt in range(1, MODEL_DOWNLOAD_MAX_RETRIES + 1):
            logger.info(
                "Downloading requested model file '%s' from Supabase bucket '%s' (attempt %d/%d)",
                remote_path,
                SUPABASE_MODELS_BUCKET,
                attempt,
                MODEL_DOWNLOAD_MAX_RETRIES,
            )
            try:
                data = client.storage.from_(
                    SUPABASE_MODELS_BUCKET
                ).download(remote_path)

                if not data:
                    raise RuntimeError(
                        f"Empty response downloading '{remote_path}' "
                        f"from bucket '{SUPABASE_MODELS_BUCKET}'"
                    )

                tmp_fd, tmp_name = tempfile.mkstemp(
                    prefix=".dl_",
                    suffix=".part",
                    dir=str(dest_path.parent),
                )
                tmp_path = Path(tmp_name)

                try:
                    with open(tmp_fd, "wb") as handle:
                        handle.write(data)

                    tmp_path.replace(dest_path)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                break
            except Exception as exc:
                if attempt >= MODEL_DOWNLOAD_MAX_RETRIES:
                    raise
                delay = MODEL_DOWNLOAD_RETRY_DELAY * attempt
                logger.warning(
                    "Supabase download attempt %d/%d failed for '%s' (%s); retrying in %.1fs...",
                    attempt,
                    MODEL_DOWNLOAD_MAX_RETRIES,
                    remote_path,
                    exc.__class__.__name__,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)

    return find_missing_files(missing_files, models_dir)


def _ensure_files_available(
    required_files: tuple[str, ...] | list[str],
    models_dir: Path,
) -> dict[str, Any]:
    """Download only the requested files when they are missing."""

    invalid_files = [
        rel_path
        for rel_path in required_files
        if rel_path not in REQUIRED_MODEL_FILES
    ]

    if invalid_files:
        return {
            "status": "error",
            "provider": MODEL_STORAGE_PROVIDER,
            "missing": invalid_files,
            "error": "Requested files are not registered model artifacts.",
        }

    missing = find_missing_files(required_files, models_dir)

    if not missing:
        return {
            "status": "ready",
            "provider": "local",
            "missing": [],
        }

    if not AUTO_DOWNLOAD_MODELS or MODEL_STORAGE_PROVIDER in {"", "none"}:
        logger.warning(
            "Requested model files are missing: %s. "
            "Automatic downloading is disabled.",
            missing,
        )

        return {
            "status": "missing",
            "provider": MODEL_STORAGE_PROVIDER,
            "missing": missing,
        }

    with _sync_lock:
        # Check again in case another request downloaded these files.
        missing = find_missing_files(required_files, models_dir)

        if not missing:
            return {
                "status": "ready",
                "provider": "local",
                "missing": [],
            }

        try:
            if MODEL_STORAGE_PROVIDER == "huggingface":
                remaining = _download_from_huggingface(
                    models_dir,
                    missing,
                )

            elif MODEL_STORAGE_PROVIDER == "supabase":
                remaining = _download_from_supabase(
                    models_dir,
                    missing,
                )

            else:
                raise RuntimeError(
                    f"Unsupported MODEL_STORAGE_PROVIDER="
                    f"'{MODEL_STORAGE_PROVIDER}'. Expected 'none', "
                    "'huggingface', or 'supabase'."
                )

            return {
                "status": "ready" if not remaining else "incomplete",
                "provider": MODEL_STORAGE_PROVIDER,
                "missing": remaining,
            }

        except Exception as exc:
            logger.exception(
                "Requested model download failed (%s): %s",
                MODEL_STORAGE_PROVIDER,
                exc.__class__.__name__,
            )

            return {
                "status": "error",
                "provider": MODEL_STORAGE_PROVIDER,
                "missing": find_missing_files(required_files, models_dir),
                "error": "Model download failed from external storage.",
            }


def ensure_model_files_available(
    required_files: tuple[str, ...] | list[str],
    models_dir: Path = ML_MODELS_DIR,
) -> dict[str, Any]:
    """Ensure only the specified model artifacts are available."""
    return _ensure_files_available(required_files, models_dir)


def ensure_model_available(
    model_name: str,
    models_dir: Path = ML_MODELS_DIR,
) -> dict[str, Any]:
    """Ensure the artifact files for one named model are available."""

    if model_name not in MODEL_FILE_GROUPS:
        return {
            "status": "error",
            "provider": MODEL_STORAGE_PROVIDER,
            "missing": [],
            "error": (
                f"Unknown model '{model_name}'. Expected one of: "
                f"{', '.join(MODEL_FILE_GROUPS)}"
            ),
        }

    return ensure_model_files_available(
        MODEL_FILE_GROUPS[model_name],
        models_dir,
    )


def ensure_models_available(
    models_dir: Path = ML_MODELS_DIR,
) -> dict[str, Any]:
    """Ensure all four models are available. Retained for compatibility."""
    return ensure_model_files_available(
        REQUIRED_MODEL_FILES,
        models_dir,
    )

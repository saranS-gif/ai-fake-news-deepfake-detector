"""Shared helpers for detection record building, persistence, and error handling."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import tempfile
from threading import Lock
from typing import Any, Callable, Optional
from uuid import uuid4

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from app.models.response_models import DetectionResponse, DetectionType
from app.services.firebase_service import save_detection_history_firestore
from app.services.model_service import CorruptMediaError, ModelUnavailableError
from app.services.storage_service import upload_file
from app.services.supabase_service import SupabaseServiceError, save_detection_result

logger = logging.getLogger(__name__)
_FALLBACK_LOCK = Lock()
_FALLBACK_FILE = Path(tempfile.gettempdir()) / "ai_detector_history_fallback.json"


def save_local_fallback_record(record: dict[str, Any]) -> dict[str, Any]:
    """Store detection record locally in temp storage when remote DB is paused/unavailable."""
    saved = dict(record)
    saved["result_id"] = str(saved.get("result_id") or uuid4())
    created = saved.get("created_at") or datetime.now(timezone.utc)
    iso_ts = created.isoformat() if isinstance(created, datetime) else str(created)

    serializable = {
        "result_id": saved["result_id"],
        "user_id": saved.get("user_id"),
        "file_name": saved.get("file_name"),
        "file_url": saved.get("file_url"),
        "storage_path": saved.get("storage_path"),
        "detection_type": saved.get("detection_type"),
        "result": saved.get("result"),
        "confidence": float(saved.get("confidence", 0.0)),
        "status": saved.get("status", "completed"),
        "created_at": iso_ts,
    }
    with _FALLBACK_LOCK:
        rows = []
        if _FALLBACK_FILE.exists():
            try:
                rows = json.loads(_FALLBACK_FILE.read_text(encoding="utf-8"))
            except Exception:
                rows = []
        rows.insert(0, serializable)
        _FALLBACK_FILE.write_text(json.dumps(rows[:500]), encoding="utf-8")
    return saved


def get_local_fallback_history(user_id: str, limit: int = 100) -> list[dict[str, Any]]:
    """Read user-scoped fallback detection history from temp storage."""
    with _FALLBACK_LOCK:
        if not _FALLBACK_FILE.exists():
            return []
        try:
            rows = json.loads(_FALLBACK_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return [r for r in rows if r.get("user_id") == user_id][:limit]


def get_local_fallback_result(result_id: str) -> Optional[dict[str, Any]]:
    """Look up a single fallback detection record by result_id."""
    with _FALLBACK_LOCK:
        if not _FALLBACK_FILE.exists():
            return None
        try:
            rows = json.loads(_FALLBACK_FILE.read_text(encoding="utf-8"))
        except Exception:
            return None
    for row in rows:
        if row.get("result_id") == result_id:
            return row
    return None


def build_detection_record(
    *,
    user_id: str,
    detection_type: str,
    prediction: dict[str, Any],
    file_name: Optional[str] = None,
    file_url: Optional[str] = None,
    storage_path: Optional[str] = None,
) -> dict[str, Any]:
    """Build the detection fields shared by all detection routes."""
    return {
        "user_id": user_id,
        "file_name": file_name,
        "file_url": file_url,
        "storage_path": storage_path,
        "detection_type": detection_type,
        "result": prediction["result"],
        "confidence": prediction["confidence"],
        "status": "completed",
        "created_at": datetime.now(timezone.utc),
    }


async def run_media_detection(
    *,
    user_id: str,
    file_name: str,
    file_data: bytes,
    detection_type: DetectionType,
    predictor: Callable[[bytes], dict[str, Any]],
) -> DetectionResponse:
    """Run inference on validated media bytes, store artifacts, and persist history."""
    safe_name = Path(file_name or "upload").name
    try:
        prediction = await run_in_threadpool(predictor, file_data)
    except CorruptMediaError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"{detection_type.capitalize()} model inference failed") from exc

    created_at = datetime.now(timezone.utc)
    stored_file = {"file_url": None, "storage_path": None}
    try:
        stored_file = upload_file(user_id, safe_name, file_data, detection_type)
        record = save_detection_result(
            {
                "user_id": user_id,
                "file_name": safe_name,
                "file_url": stored_file["file_url"],
                "storage_path": stored_file["storage_path"],
                "detection_type": detection_type,
                "result": prediction["result"],
                "confidence": prediction["confidence"],
                "status": "completed",
                "created_at": created_at,
            }
        )
    except SupabaseServiceError as exc:
        logger.warning("Supabase unavailable during %s detection (%s); using local fallback.", detection_type, exc)
        record = save_local_fallback_record(
            {
                "user_id": user_id,
                "file_name": safe_name,
                "file_url": None,
                "storage_path": None,
                "detection_type": detection_type,
                "result": prediction["result"],
                "confidence": prediction["confidence"],
                "status": "completed",
                "created_at": created_at,
            }
        )

    if not record.get("file_name"):
        record["file_name"] = safe_name
    if not record.get("file_url") and stored_file.get("file_url"):
        record["file_url"] = stored_file["file_url"]

    save_detection_history_firestore(
        user_id=user_id,
        detection_type=detection_type,
        prediction=prediction["result"],
        confidence=prediction["confidence"],
        filename=safe_name,
        timestamp=created_at,
    )
    return DetectionResponse.from_record(
        record,
        detection_type_override=detection_type,
        message=prediction.get("message"),
    )

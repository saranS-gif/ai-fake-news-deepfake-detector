"""Supabase Storage upload, URL, and deletion operations."""

import mimetypes
from pathlib import Path
from uuid import uuid4

from app.config import SUPABASE_STORAGE_BUCKET
from app.services.supabase_service import SupabaseServiceError, _get_client


def upload_file(
    user_id: str,
    file_name: str,
    file_data: bytes,
    detection_type: str,
) -> dict[str, str]:
    """Upload bytes to a user-scoped Supabase Storage path."""
    safe_name = Path(file_name).name
    folder = {"image": "images", "video": "videos", "audio": "audio"}[detection_type]
    storage_path = f"uploads/{user_id}/{folder}/{uuid4().hex}-{safe_name}"
    content_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    try:
        _get_client().storage.from_(SUPABASE_STORAGE_BUCKET).upload(
            storage_path,
            file_data,
            {"content-type": content_type, "upsert": "false"},
        )
        file_url = _get_client().storage.from_(SUPABASE_STORAGE_BUCKET).get_public_url(storage_path)
    except Exception as exc:
        if isinstance(exc, SupabaseServiceError):
            raise
        raise SupabaseServiceError("Supabase Storage request failed") from exc
    return {
        "storage_path": storage_path,
        "file_url": file_url,
    }


def delete_file(storage_path: str) -> None:
    """Delete an object by its bucket-relative path."""
    try:
        _get_client().storage.from_(SUPABASE_STORAGE_BUCKET).remove([storage_path])
    except Exception as exc:
        if isinstance(exc, SupabaseServiceError):
            raise
        raise SupabaseServiceError("Supabase Storage request failed") from exc
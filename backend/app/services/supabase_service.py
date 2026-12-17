"""Supabase PostgreSQL persistence for profiles and detection records."""

from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional
from uuid import UUID

from supabase import Client, create_client

from app.config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL


class SupabaseServiceError(RuntimeError):
    """Raised when Supabase is unavailable or its configuration is incomplete."""


_client: Optional[Client] = None
_client_lock = Lock()
_use_core_columns_only = False


def _get_client() -> Client:
    """Create and return the Supabase client."""
    global _client

    if _client is not None:
        return _client

    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        raise SupabaseServiceError(
            "Supabase URL and service role key must be configured"
        )

    with _client_lock:
        if _client is None:
            try:
                _client = create_client(
                    SUPABASE_URL,
                    SUPABASE_SERVICE_ROLE_KEY,
                )
            except Exception as exc:
                raise SupabaseServiceError(
                    "Could not initialize Supabase"
                ) from exc

    return _client


def _run(operation: Any) -> Any:
    """Run a Supabase operation and convert errors to service errors."""
    try:
        return operation()
    except SupabaseServiceError:
        raise
    except Exception as exc:
        raise SupabaseServiceError(
            "Supabase request failed"
        ) from exc


def save_user_profile(
    user_id: str,
    name: Optional[str],
    email: Optional[str],
) -> None:
    """
    Create or update the authenticated user's profile.

    Firebase UID is stored in the Supabase firebase_uid column.
    """
    _run(
        lambda: _get_client()
        .table("users")
        .upsert(
            {
                "firebase_uid": user_id,
                "name": name,
                "email": email,
            },
            on_conflict="firebase_uid",
        )
        .execute()
    )


def save_detection_result(result: dict[str, Any]) -> dict[str, Any]:
    """Persist a detection result and return it with result_id."""
    payload = dict(result)

    # Make sure created_at exists.
    payload["created_at"] = payload.get(
        "created_at",
        datetime.now(timezone.utc),
    ).isoformat()

    # Map user_id -> firebase_uid if needed
    if "user_id" in payload:
        payload["firebase_uid"] = payload.pop("user_id")

    def _do_insert():
        global _use_core_columns_only
        core_payload = {
            "firebase_uid": payload.get("firebase_uid"),
            "detection_type": payload.get("detection_type"),
            "result": payload.get("result"),
            "confidence": payload.get("confidence"),
            "status": payload.get("status", "completed"),
            "created_at": payload.get("created_at"),
        }
        if _use_core_columns_only:
            return _get_client().table("detection_results").insert(core_payload).execute()
        try:
            return _get_client().table("detection_results").insert(payload).execute()
        except Exception:
            # Fallback to core columns accepted by live schema and remember to avoid double-inserts
            _use_core_columns_only = True
            return _get_client().table("detection_results").insert(core_payload).execute()

    response = _run(_do_insert)

    if not response.data:
        raise SupabaseServiceError(
            "Supabase did not return the inserted detection"
        )

    saved = dict(response.data[0])

    # Convert Supabase id -> API result_id
    saved["result_id"] = str(saved.pop("id"))

    return saved


def get_detection_result(
    result_id: str,
) -> Optional[dict[str, Any]]:
    """Return one detection by ID, or None when it does not exist."""
    normalized_id: Any = result_id
    try:
        normalized_id = int(result_id)
    except (ValueError, TypeError):
        try:
            normalized_id = str(UUID(result_id))
        except (ValueError, TypeError):
            pass

    response = _run(
        lambda: _get_client()
        .table("detection_results")
        .select("*")
        .eq("id", normalized_id)
        .limit(1)
        .execute()
    )

    if not response.data:
        return None

    result = dict(response.data[0])
    result["result_id"] = str(result.pop("id"))

    return result


def get_user_history(
    user_id: str,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Return a user's newest detection results first."""
    response = _run(
        lambda: _get_client()
        .table("detection_results")
        .select("*")
        .eq("firebase_uid", user_id)
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )

    results = []

    for row in response.data or []:
        result = dict(row)
        result["result_id"] = str(result.pop("id"))
        results.append(result)

    return results
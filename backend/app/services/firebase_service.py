"""Firebase Admin initialization and REST-based Firestore detection history persistence."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Any, Optional

import firebase_admin
from firebase_admin import credentials
from google.auth.transport.requests import AuthorizedSession

from app.config import FIREBASE_PROJECT_ID, FIREBASE_SERVICE_ACCOUNT_JSON

logger = logging.getLogger(__name__)

_initialization_lock = Lock()
_firestore_disabled = False
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SERVICE_ACCOUNT = BASE_DIR / "firebase-service-account.json"
ALTERNATIVE_KEY_FILE = BASE_DIR / "firebase-key.json"
FIRESTORE_COLLECTION = "detection_history"
_FIRESTORE_SCOPE = ["https://www.googleapis.com/auth/datastore"]


def initialize_firebase() -> firebase_admin.App:
    """Initialize Firebase once, using application-default or configured credentials."""
    try:
        return firebase_admin.get_app()
    except ValueError:
        pass

    with _initialization_lock:
        try:
            return firebase_admin.get_app()
        except ValueError:
            options: dict[str, str] = {}
            if FIREBASE_PROJECT_ID:
                options["projectId"] = FIREBASE_PROJECT_ID

            if FIREBASE_SERVICE_ACCOUNT_JSON:
                try:
                    service_account_info = json.loads(FIREBASE_SERVICE_ACCOUNT_JSON)
                    private_key = service_account_info.get("private_key")
                    if isinstance(private_key, str) and "\\n" in private_key:
                        service_account_info["private_key"] = private_key.replace("\\n", "\n")
                    credential = credentials.Certificate(service_account_info)
                except Exception as exc:
                    raise RuntimeError("Invalid FIREBASE_SERVICE_ACCOUNT_JSON configuration") from exc
            else:
                credential_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
                if credential_path and os.path.exists(credential_path):
                    credential = credentials.Certificate(credential_path)
                elif DEFAULT_SERVICE_ACCOUNT.exists():
                    credential = credentials.Certificate(str(DEFAULT_SERVICE_ACCOUNT))
                elif ALTERNATIVE_KEY_FILE.exists():
                    credential = credentials.Certificate(str(ALTERNATIVE_KEY_FILE))
                else:
                    credential = None
            return firebase_admin.initialize_app(credential, options or None)


def _get_firestore_session() -> tuple[AuthorizedSession, str]:
    app = initialize_firebase()
    project_id = FIREBASE_PROJECT_ID or getattr(app, "project_id", None)
    if not project_id:
        raise RuntimeError("Firebase project ID is not configured")
    google_cred = app.credential.get_credential()
    if hasattr(google_cred, "with_scopes"):
        google_cred = google_cred.with_scopes(_FIRESTORE_SCOPE)
    return AuthorizedSession(google_cred), project_id


def save_detection_history_firestore(
    *,
    user_id: str,
    detection_type: str,
    prediction: str,
    confidence: float,
    filename: Optional[str],
    timestamp: Optional[datetime] = None,
) -> Optional[str]:
    """Save detection metadata into Firestore REST API (avoids gRPC/TensorFlow conflicts)."""
    global _firestore_disabled
    if _firestore_disabled:
        return None
    try:
        session, project_id = _get_firestore_session()
        ts = (timestamp or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        url = (
            f"https://firestore.googleapis.com/v1/projects/{project_id}"
            f"/databases/(default)/documents/{FIRESTORE_COLLECTION}"
        )
        fields: dict[str, Any] = {
            "user_id": {"stringValue": user_id},
            "detection_type": {"stringValue": detection_type},
            "prediction": {"stringValue": prediction},
            "confidence": {"doubleValue": float(confidence)},
            "timestamp": {"timestampValue": ts},
        }
        if filename is not None:
            fields["filename"] = {"stringValue": filename}
        else:
            fields["filename"] = {"nullValue": None}

        resp = session.post(url, json={"fields": fields}, timeout=4.0)
        if resp.status_code == 403:
            _firestore_disabled = True
            logger.warning("Firestore REST API unavailable (403): %s", resp.text[:240])
            return None
        resp.raise_for_status()
        doc_name = resp.json().get("name", "")
        return doc_name.rsplit("/", maxsplit=1)[-1] if doc_name else None
    except Exception as exc:
        logger.warning("Firestore history write skipped/failed: %s", exc)
        return None


def get_user_firestore_history(user_id: str, limit: int = 100) -> list[dict[str, Any]]:
    """Fetch a user's Firestore detection history records scoped strictly to `user_id`."""
    if _firestore_disabled:
        raise RuntimeError("Cloud Firestore API is disabled")
    session, project_id = _get_firestore_session()
    url = f"https://firestore.googleapis.com/v1/projects/{project_id}/databases/(default)/documents:runQuery"
    query_body = {
        "structuredQuery": {
            "from": [{"collectionId": FIRESTORE_COLLECTION}],
            "where": {
                "fieldFilter": {
                    "field": {"fieldPath": "user_id"},
                    "op": "EQUAL",
                    "value": {"stringValue": user_id},
                }
            },
            "orderBy": [{"field": {"fieldPath": "timestamp"}, "direction": "DESCENDING"}],
            "limit": limit,
        }
    }
    resp = session.post(url, json=query_body, timeout=4.0)
    if resp.status_code == 403:
        _firestore_disabled = True
        raise RuntimeError("Cloud Firestore API is disabled")
    resp.raise_for_status()

    rows: list[dict[str, Any]] = []
    for entry in resp.json():
        doc = entry.get("document")
        if not doc:
            continue
        fields = doc.get("fields", {})
        rows.append(
            {
                "result_id": doc.get("name", "").rsplit("/", maxsplit=1)[-1],
                "user_id": fields.get("user_id", {}).get("stringValue"),
                "detection_type": fields.get("detection_type", {}).get("stringValue", "text"),
                "result": fields.get("prediction", {}).get("stringValue", "UNCERTAIN"),
                "confidence": float(fields.get("confidence", {}).get("doubleValue", 0.0)),
                "file_name": fields.get("filename", {}).get("stringValue"),
                "file_url": None,
                "created_at": fields.get("timestamp", {}).get("timestampValue") or datetime.now(timezone.utc),
            }
        )
    return rows

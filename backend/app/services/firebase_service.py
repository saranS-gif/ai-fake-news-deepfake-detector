"""Firebase Admin initialization for ID-token verification."""

from threading import Lock

import firebase_admin
from firebase_admin import credentials

from app.config import FIREBASE_PROJECT_ID

_initialization_lock = Lock()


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

            credential_path = __import__("os").getenv("GOOGLE_APPLICATION_CREDENTIALS")
            credential = credentials.Certificate(credential_path) if credential_path else None
            return firebase_admin.initialize_app(credential, options or None)
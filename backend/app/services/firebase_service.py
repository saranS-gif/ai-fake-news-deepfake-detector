from pathlib import Path
from threading import Lock
import os

import firebase_admin
from firebase_admin import credentials

from app.config import FIREBASE_PROJECT_ID

_initialization_lock = Lock()
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SERVICE_ACCOUNT = BASE_DIR / "firebase-service-account.json"
ALTERNATIVE_KEY_FILE = BASE_DIR / "firebase-key.json"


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
import json
import os
from pathlib import Path

import firebase_admin
from firebase_admin import auth, credentials

BASE_DIR = Path(__file__).resolve().parent.parent
SERVICE_ACCOUNT_FILE = BASE_DIR / "firebase-service-account.json"
KEY_FILE = BASE_DIR / "firebase-key.json"

try:
    firebase_admin.get_app()
except ValueError:
    service_account_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
    credential_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if service_account_json:
        info = json.loads(service_account_json)
        if isinstance(info.get("private_key"), str) and "\\n" in info["private_key"]:
            info["private_key"] = info["private_key"].replace("\\n", "\n")
        cred = credentials.Certificate(info)
    elif credential_path and os.path.exists(credential_path):
        cred = credentials.Certificate(credential_path)
    elif SERVICE_ACCOUNT_FILE.exists():
        cred = credentials.Certificate(str(SERVICE_ACCOUNT_FILE))
    elif KEY_FILE.exists():
        cred = credentials.Certificate(str(KEY_FILE))
    else:
        cred = None
    firebase_admin.initialize_app(cred)


def verify_firebase_token(id_token: str):
    decoded_token = auth.verify_id_token(id_token, clock_skew_seconds=10)
    return decoded_token
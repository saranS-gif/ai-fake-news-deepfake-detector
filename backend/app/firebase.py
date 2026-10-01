from pathlib import Path

import firebase_admin
from firebase_admin import credentials, auth


BASE_DIR = Path(__file__).resolve().parent.parent
SERVICE_ACCOUNT_FILE = BASE_DIR / "firebase-service-account.json"


cred = credentials.Certificate(str(SERVICE_ACCOUNT_FILE))

firebase_admin.initialize_app(cred)


def verify_firebase_token(id_token: str):
    decoded_token = auth.verify_id_token(id_token)
    return decoded_token
"""Environment-backed application configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()


def _read_origins() -> tuple[str, ...]:
    origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:5173",
    )
    return tuple(origin.strip().rstrip("/") for origin in origins.split(",") if origin.strip())


def _read_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID")
FIREBASE_SERVICE_ACCOUNT_JSON = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip() or None

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
SUPABASE_STORAGE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "uploads")

CORS_ORIGINS = _read_origins()
CORS_ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX", "").strip() or None

MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "100"))
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
HISTORY_DEFAULT_LIMIT = 100
HISTORY_MAX_LIMIT = 500

_models_dir_override = os.getenv("ML_MODELS_DIR", "").strip()
ML_MODELS_DIR = (
    Path(_models_dir_override).expanduser().resolve()
    if _models_dir_override
    else (BASE_DIR.parent / "ml_training" / "models")
)

MODEL_STORAGE_PROVIDER = os.getenv("MODEL_STORAGE_PROVIDER", "none").strip().lower()
HF_MODEL_REPO_ID = os.getenv("HF_MODEL_REPO_ID", "").strip() or None
HF_MODEL_REVISION = os.getenv("HF_MODEL_REVISION", "main").strip() or "main"
HF_TOKEN = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
SUPABASE_MODELS_BUCKET = os.getenv("SUPABASE_MODELS_BUCKET", "").strip() or None
SUPABASE_MODELS_PREFIX = os.getenv("SUPABASE_MODELS_PREFIX", "").strip().strip("/")
AUTO_DOWNLOAD_MODELS = _read_bool("AUTO_DOWNLOAD_MODELS", True)

ALLOWED_FILE_TYPES = {
    "image": {
        ".jpg": {"image/jpeg"},
        ".jpeg": {"image/jpeg"},
        ".png": {"image/png"},
        ".webp": {"image/webp"},
    },
    "video": {
        ".mp4": {"video/mp4"},
        ".mov": {"video/quicktime"},
        ".webm": {"video/webm"},
    },
    "audio": {
        ".mp3": {"audio/mpeg", "audio/mp3"},
        ".wav": {"audio/wav", "audio/x-wav"},
        ".m4a": {"audio/mp4", "audio/x-m4a"},
        ".ogg": {"audio/ogg", "application/ogg"},
    },
}

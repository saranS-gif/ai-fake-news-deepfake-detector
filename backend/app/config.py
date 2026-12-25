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
    return tuple(
        origin.strip().rstrip("/")
        for origin in origins.split(",")
        if origin.strip() and origin.strip() != "*"
    )


def _clean_env(name: str, default: str = "") -> str:
    raw = os.getenv(name, default)
    return raw.strip().strip('"').strip("'")


def _read_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _read_preload_models() -> tuple[str, ...]:
    raw = _clean_env("PRELOAD_MODELS")
    seen: list[str] = []
    for item in raw.split(","):
        name = item.strip().lower()
        if name and name not in seen:
            seen.append(name)
    return tuple(seen)


def _detect_low_memory_container(
    threshold_bytes: int = 768 * 1024 * 1024,
    cgroup_paths: tuple[Path, ...] = (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ),
) -> bool:
    """Return True when running inside a memory-capped container <= 768 MB (e.g., 512 MB Render Free)."""
    for path in cgroup_paths:
        try:
            raw = path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            limit = int(raw)
        except ValueError:
            continue
        if 0 < limit <= threshold_bytes:
            return True
    return False


def _read_allow_heavy_models() -> bool:
    raw = _clean_env("ALLOW_HEAVY_MODELS")
    if raw:
        return raw.lower() in {"1", "true", "yes", "on"}
    return not _detect_low_memory_container()


ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
DEBUG = _read_bool("DEBUG", ENVIRONMENT != "production")
ENABLE_API_DOCS = _read_bool("ENABLE_API_DOCS", ENVIRONMENT != "production")

FIREBASE_PROJECT_ID = _clean_env("FIREBASE_PROJECT_ID") or None
_raw_firebase_sa = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
if (
    len(_raw_firebase_sa) >= 2
    and _raw_firebase_sa[0] == _raw_firebase_sa[-1]
    and _raw_firebase_sa[0] in {"'", '"'}
    and not _raw_firebase_sa.startswith('{"')
):
    _raw_firebase_sa = _raw_firebase_sa[1:-1].strip()
FIREBASE_SERVICE_ACCOUNT_JSON = _raw_firebase_sa or None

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

MODEL_STORAGE_PROVIDER = _clean_env("MODEL_STORAGE_PROVIDER", "none").lower()
HF_MODEL_REPO_ID = _clean_env("HF_MODEL_REPO_ID") or None
HF_MODEL_REVISION = _clean_env("HF_MODEL_REVISION", "main") or "main"
HF_TOKEN = (_clean_env("HF_TOKEN") or _clean_env("HUGGING_FACE_HUB_TOKEN")) or None
SUPABASE_MODELS_BUCKET = _clean_env("SUPABASE_MODELS_BUCKET") or None
SUPABASE_MODELS_PREFIX = _clean_env("SUPABASE_MODELS_PREFIX").strip("/")
AUTO_DOWNLOAD_MODELS = _read_bool("AUTO_DOWNLOAD_MODELS", True)
PRELOAD_MODELS = _read_preload_models()
ALLOW_HEAVY_MODELS = _read_allow_heavy_models()
MODEL_DOWNLOAD_MAX_RETRIES = max(1, int(os.getenv("MODEL_DOWNLOAD_MAX_RETRIES", "3")))
MODEL_DOWNLOAD_RETRY_DELAY = max(0.0, float(os.getenv("MODEL_DOWNLOAD_RETRY_DELAY", "2.0")))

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

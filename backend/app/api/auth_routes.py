"""Firebase ID-token verification endpoints and shared authentication dependency."""

import logging
from threading import Lock
import time
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
# pyrefly: ignore[missing-import]
from firebase_admin import auth
from starlette.concurrency import run_in_threadpool

from app.models.request_models import TokenVerificationRequest
from app.models.response_models import AuthResponse
from app.services.firebase_service import initialize_firebase
from app.services.supabase_service import SupabaseServiceError, save_user_profile

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])
bearer_scheme = HTTPBearer(auto_error=False)
_profile_sync_lock = Lock()
_profile_sync_cache: dict[tuple[str, Optional[str], Optional[str]], float] = {}
_PROFILE_SYNC_TTL_SECONDS = 300.0


def _sync_user_profile_cached(uid: str, name: Optional[str], email: Optional[str], *, force: bool = False) -> None:
    key = (uid, name, email)
    now = time.monotonic()
    if not force:
        with _profile_sync_lock:
            last_synced = _profile_sync_cache.get(key)
            if last_synced is not None and (now - last_synced) < _PROFILE_SYNC_TTL_SECONDS:
                return
    try:
        save_user_profile(uid, name, email)
        with _profile_sync_lock:
            _profile_sync_cache[key] = time.monotonic()
    except SupabaseServiceError as exc:
        logger.warning("Could not sync user profile to Supabase: %s", exc)


def _verify_id_token(id_token: str, *, force_profile_sync: bool = False) -> dict[str, Any]:
    token = (id_token or "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Firebase bearer token is required")

    app = initialize_firebase()
    try:
        claims = auth.verify_id_token(token, check_revoked=True, clock_skew_seconds=10)
    except auth.ExpiredIdTokenError as exc:
        logger.warning("Firebase ID token rejected: token expired")
        raise HTTPException(status_code=401, detail="Invalid or expired Firebase ID token") from exc
    except auth.RevokedIdTokenError as exc:
        logger.warning("Firebase ID token rejected: token revoked")
        raise HTTPException(status_code=401, detail="Invalid or expired Firebase ID token") from exc
    except auth.UserDisabledError as exc:
        logger.warning("Firebase ID token rejected: user account disabled")
        raise HTTPException(status_code=401, detail="Firebase user account is disabled") from exc
    except auth.InvalidIdTokenError as exc:
        err_lower = str(exc).lower()
        if "audience" in err_lower or "issuer" in err_lower:
            logger.warning(
                "Firebase ID token rejected: project mismatch (backend project_id=%s)",
                getattr(app, "project_id", None),
            )
        else:
            logger.warning("Firebase ID token rejected: invalid token (%s)", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Invalid or expired Firebase ID token") from exc
    except ValueError as exc:
        if "project id" in str(exc).lower():
            logger.error("Firebase verification misconfigured: missing project ID")
            raise HTTPException(
                status_code=503,
                detail="Firebase authentication is not properly configured on the server",
            ) from exc
        logger.warning("Firebase ID token rejected: malformed token input")
        raise HTTPException(status_code=401, detail="Invalid or expired Firebase ID token") from exc

    if claims.get("uid"):
        _sync_user_profile_cached(claims["uid"], claims.get("name"), claims.get("email"), force=force_profile_sync)
    return claims


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> dict[str, Any]:
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not (credentials.credentials or "").strip()
    ):
        raise HTTPException(status_code=401, detail="Firebase bearer token is required")

    claims = await run_in_threadpool(_verify_id_token, credentials.credentials)
    if not claims.get("uid"):
        raise HTTPException(status_code=401, detail="Firebase token does not contain a user ID")
    return claims


@router.post("/verify", response_model=AuthResponse)
async def verify_token(request: TokenVerificationRequest) -> AuthResponse:
    claims = await run_in_threadpool(_verify_id_token, request.id_token, force_profile_sync=True)
    return AuthResponse(
        success=True,
        user_id=claims["uid"],
        email=claims.get("email"),
    )


@router.get("/verify", response_model=AuthResponse)
async def verify_token_get(user: dict = Depends(get_current_user)) -> AuthResponse:
    return AuthResponse(
        success=True,
        user_id=user["uid"],
        email=user.get("email"),
    )
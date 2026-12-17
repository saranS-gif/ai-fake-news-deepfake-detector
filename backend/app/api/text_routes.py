"""Fake-news text detection endpoints (/api/detect/text and /api/detect/news)."""

from datetime import datetime, timezone
import logging

from fastapi import APIRouter, Depends, HTTPException
from starlette.concurrency import run_in_threadpool

from app.api.auth_routes import get_current_user
from app.models.request_models import TextDetectionRequest
from app.models.response_models import DetectionResponse, DetectionType
from app.services.firebase_service import save_detection_history_firestore
from app.services.model_service import CorruptMediaError, ModelUnavailableError, predict_news
from app.services.supabase_service import SupabaseServiceError, save_detection_result
from app.utils.helpers import save_local_fallback_record

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/detect", tags=["Detection"])


async def _handle_news_request(
    request: TextDetectionRequest,
    user: dict,
    response_type: DetectionType,
) -> DetectionResponse:
    try:
        prediction = await run_in_threadpool(
            predict_news,
            title=request.title,
            content=request.content,
            text=request.text,
        )
    except CorruptMediaError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="News model inference failed") from exc

    created_at = datetime.now(timezone.utc)
    payload = {
        "user_id": user["uid"],
        "file_name": None,
        "file_url": None,
        "storage_path": None,
        "detection_type": "text",
        "result": prediction["result"],
        "confidence": prediction["confidence"],
        "status": "completed",
        "created_at": created_at,
    }
    try:
        # Persist "text" to Supabase detection_results to satisfy its existing CHECK constraint
        record = save_detection_result(payload)
    except SupabaseServiceError as exc:
        logger.warning("Supabase unavailable during %s detection (%s); using local fallback.", response_type, exc)
        record = save_local_fallback_record({**payload, "detection_type": response_type})

    save_detection_history_firestore(
        user_id=user["uid"],
        detection_type=response_type,
        prediction=prediction["result"],
        confidence=prediction["confidence"],
        filename=None,
        timestamp=created_at,
    )
    return DetectionResponse.from_record(
        record,
        detection_type_override=response_type,
        message=prediction.get("message"),
    )


@router.post("/text", response_model=DetectionResponse)
async def detect_text(
    request: TextDetectionRequest,
    user: dict = Depends(get_current_user),
) -> DetectionResponse:
    return await _handle_news_request(request, user, response_type="text")


@router.post("/news", response_model=DetectionResponse)
async def detect_news(
    request: TextDetectionRequest,
    user: dict = Depends(get_current_user),
) -> DetectionResponse:
    return await _handle_news_request(request, user, response_type="news")

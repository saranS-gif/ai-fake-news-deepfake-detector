"""Video detection endpoint."""

from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.auth_routes import get_current_user
from app.config import MAX_UPLOAD_SIZE_BYTES
from app.models.response_models import DetectionResponse
from app.services.model_service import predict_video
from app.utils.file_validation import validate_uploaded_file
from app.utils.helpers import run_media_detection

router = APIRouter(prefix="/api/detect", tags=["Detection"])


@router.post("/video", response_model=DetectionResponse)
async def detect_video(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
) -> DetectionResponse:
    file_data = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    validate_uploaded_file(file.filename, file.content_type, len(file_data), "video")
    suffix = Path(file.filename or "upload.mp4").suffix.lower() or ".mp4"
    return await run_media_detection(
        user_id=user["uid"],
        file_name=file.filename or "upload.mp4",
        file_data=file_data,
        detection_type="video",
        predictor=lambda data: predict_video(data, suffix=suffix),
    )

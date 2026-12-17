"""Audio detection endpoint."""

from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.auth_routes import get_current_user
from app.config import MAX_UPLOAD_SIZE_BYTES
from app.models.response_models import DetectionResponse
from app.services.model_service import predict_audio
from app.utils.file_validation import validate_uploaded_file
from app.utils.helpers import run_media_detection

router = APIRouter(prefix="/api/detect", tags=["Detection"])


@router.post("/audio", response_model=DetectionResponse)
async def detect_audio(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
) -> DetectionResponse:
    file_data = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    validate_uploaded_file(file.filename, file.content_type, len(file_data), "audio")
    suffix = Path(file.filename or "upload.wav").suffix.lower() or ".wav"
    return await run_media_detection(
        user_id=user["uid"],
        file_name=file.filename or "upload.wav",
        file_data=file_data,
        detection_type="audio",
        predictor=lambda data: predict_audio(data, suffix=suffix),
    )

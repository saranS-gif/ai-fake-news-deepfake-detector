"""Image detection endpoint."""

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.auth_routes import get_current_user
from app.config import MAX_UPLOAD_SIZE_BYTES
from app.models.response_models import DetectionResponse
from app.services.model_service import predict_image
from app.utils.file_validation import validate_uploaded_file
from app.utils.helpers import run_media_detection

router = APIRouter(prefix="/api/detect", tags=["Detection"])


@router.post("/image", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
) -> DetectionResponse:
    file_data = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    validate_uploaded_file(file.filename, file.content_type, len(file_data), "image")
    return await run_media_detection(
        user_id=user["uid"],
        file_name=file.filename or "upload.jpg",
        file_data=file_data,
        detection_type="image",
        predictor=predict_image,
    )

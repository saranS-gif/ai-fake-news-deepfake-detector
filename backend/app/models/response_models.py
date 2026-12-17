"""Validated API response schemas."""

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

DetectionType = Literal["image", "video", "audio", "text", "news"]
DetectionLabel = Literal["REAL", "FAKE", "AI_GENERATED", "UNCERTAIN"]

_DEFAULT_MESSAGES = {
    ("image", "FAKE"): "Deepfake image detected",
    ("image", "REAL"): "Authentic image detected",
    ("video", "FAKE"): "Deepfake video detected",
    ("video", "REAL"): "Authentic video detected",
    ("audio", "FAKE"): "AI-generated audio detected",
    ("audio", "REAL"): "Authentic audio detected",
    ("text", "FAKE"): "Fake news detected",
    ("text", "REAL"): "Real news detected",
    ("news", "FAKE"): "Fake news detected",
    ("news", "REAL"): "Real news detected",
}


class DetectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    success: bool
    result_id: str
    detection_type: DetectionType
    result: DetectionLabel
    prediction: DetectionLabel
    confidence: float = Field(ge=0.0, le=1.0)
    message: str
    file_name: Optional[str] = None
    file_url: Optional[str] = None
    created_at: datetime

    @classmethod
    def from_record(
        cls,
        record: dict,
        *,
        detection_type_override: Optional[DetectionType] = None,
        message: Optional[str] = None,
    ) -> "DetectionResponse":
        det_type = detection_type_override or record["detection_type"]
        label = record["result"]
        resolved_msg = message or record.get("message") or _DEFAULT_MESSAGES.get((det_type, label), f"{label} detected")
        return cls(
            success=True,
            result_id=record["result_id"],
            detection_type=det_type,
            result=label,
            prediction=label,
            confidence=record["confidence"],
            message=resolved_msg,
            file_name=record.get("file_name"),
            file_url=record.get("file_url"),
            created_at=record.get("created_at") or datetime.now(timezone.utc),
        )


class HistoryResponse(BaseModel):
    success: bool
    results: list[DetectionResponse]


class AuthResponse(BaseModel):
    success: bool
    user_id: str
    email: Optional[str] = None

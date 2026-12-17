"""Validated request schemas."""

from typing import Optional

from pydantic import BaseModel, Field, model_validator


class TextDetectionRequest(BaseModel):
    text: Optional[str] = Field(default=None, max_length=100_000)
    title: Optional[str] = Field(default=None, max_length=2_000)
    content: Optional[str] = Field(default=None, max_length=100_000)

    @model_validator(mode="after")
    def validate_non_empty_payload(self) -> "TextDetectionRequest":
        parts = [p.strip() for p in (self.title, self.content, self.text) if isinstance(p, str) and p.strip()]
        if not parts:
            raise ValueError("Provide non-empty 'text' or news 'title'/'content'")
        if len(" ".join(parts)) > 100_000:
            raise ValueError("Combined news text exceeds maximum length of 100,000 characters")
        return self


class TokenVerificationRequest(BaseModel):
    id_token: str = Field(min_length=1)

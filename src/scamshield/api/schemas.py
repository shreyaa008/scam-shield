"""Request and response shapes for the API. FastAPI uses these to validate input
and to generate the interactive docs at /docs."""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class CheckMessageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="The SMS / WhatsApp message or call transcript")
    language: Literal["en", "hi", "pa", "hinglish"] = "en"

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        value = value.replace("\x00", "").strip()  # drop null bytes and surrounding spaces
        if len(value) < 3:
            raise ValueError("Please enter at least a few characters of the message.")
        return value


class Source(BaseModel):
    n: int
    title: str
    doc_id: str
    source: str = ""
    score: float


class CheckMessageResponse(BaseModel):
    verdict: Literal["scam", "unsure", "safe"]
    scam_probability: float
    threshold: float
    language: str
    explanation: str
    language_note: Optional[str] = None
    likely_type: Optional[str] = None
    sources: list[Source] = []
    cache: Optional[Literal["exact", "semantic"]] = None
    latency_ms: float


class CheckImageResponse(BaseModel):
    verdict: Literal["likely_fake", "unsure", "likely_genuine"]
    fake_probability: float
    threshold: float
    advice: str
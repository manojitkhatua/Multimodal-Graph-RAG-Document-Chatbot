"""Shared request and response models."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response model for the health check endpoint."""

    status: str
    app: str
    version: str


class ChatRequest(BaseModel):
    """Incoming chat query payload."""

    query: str = Field(..., min_length=1, description="User question.")
    session_id: str | None = Field(default=None, description="Optional session identifier.")


class ChatResponse(BaseModel):
    """Outgoing chat answer payload."""

    answer: str
    sources: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    """Outgoing document ingestion response payload."""

    filename: str
    status: str
    message: str

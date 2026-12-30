"""Placeholder API routes for chat and document ingestion."""

from fastapi import APIRouter, HTTPException, status

from chatbot.bootstrap import get_container
from chatbot.guardrails import validate_chat_query
from chatbot.schemas.models import ChatRequest, ChatResponse, IngestResponse

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(payload: ChatRequest) -> ChatResponse:
    """Validate a chat request against guardrails (RAG not implemented yet)."""
    settings = get_container().settings
    guard = validate_chat_query(payload.query, max_length=settings.max_query_length)
    if not guard.allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=guard.reason,
        )
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Chat endpoint is not implemented yet.",
    )


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
def ingest() -> IngestResponse:
    """Handle a document ingestion request (not implemented yet)."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Ingestion endpoint is not implemented yet.",
    )

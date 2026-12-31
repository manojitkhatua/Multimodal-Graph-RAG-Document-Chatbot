"""API routes for Graph-RAG chat (sync + SSE streaming) and document ingestion."""

import json
from collections.abc import Iterator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from chatbot.bootstrap import get_container
from chatbot.guardrails import validate_chat_query
from chatbot.retrieval import answer_query, stream_answer_query
from chatbot.schemas.models import ChatRequest, ChatResponse, IngestResponse

router = APIRouter()


def _format_sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(payload: ChatRequest) -> ChatResponse:
    """Run guarded Query-Analyze -> Retrieve -> PPR -> Two-Stage Answer Generation."""
    container = get_container()
    guard = validate_chat_query(payload.query, max_length=container.settings.max_query_length)
    if not guard.allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=guard.reason,
        )

    try:
        vector_index = container.get_vector_index()
        entities, relations = container.get_legal_graph()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Local retrieval artifacts are missing: {exc}",
        ) from exc

    result = answer_query(
        guard.value,
        vector_index=vector_index,
        entities=entities,
        relations=relations,
        max_query_length=container.settings.max_query_length,
        raw_dir=container.raw_dir(),
        image_out_dir=container.processed_dir() / "query_pages",
    )
    return ChatResponse(answer=result["answer"], sources=result["sources"])


@router.post("/chat/stream", tags=["chat"])
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    """Stream live pipeline status events and answer tokens via Server-Sent Events."""
    container = get_container()
    guard = validate_chat_query(payload.query, max_length=container.settings.max_query_length)
    if not guard.allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=guard.reason,
        )

    try:
        vector_index = container.get_vector_index()
        entities, relations = container.get_legal_graph()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Local retrieval artifacts are missing: {exc}",
        ) from exc

    def event_gen() -> Iterator[str]:
        try:
            for event in stream_answer_query(
                guard.value,
                vector_index=vector_index,
                entities=entities,
                relations=relations,
                max_query_length=container.settings.max_query_length,
                raw_dir=container.raw_dir(),
                image_out_dir=container.processed_dir() / "query_pages",
            ):
                yield _format_sse(event)
        except Exception as exc:
            yield _format_sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
def ingest() -> IngestResponse:
    """Handle a document ingestion request (not implemented yet)."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Ingestion endpoint is not implemented yet.",
    )

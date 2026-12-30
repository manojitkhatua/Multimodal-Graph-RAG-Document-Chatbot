"""Hybrid vector and graph retrieval interfaces with Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Protocol

from chatbot.schemas.documents import RetrievalHit


class VectorRetriever(Protocol):
    """Contract for vector store similarity retrieval."""

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Return top_k matching hits for a query."""
        ...


class GraphRetriever(Protocol):
    """Contract for knowledge-graph context retrieval."""

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Return top_k graph-backed hits for a query."""
        ...


def rrf_fuse(
    ranked_lists: list[list[RetrievalHit]],
    *,
    k: int = 60,
    top_n: int = 5,
) -> list[RetrievalHit]:
    """Combine multiple ranked hit lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    best_hit: dict[str, RetrievalHit] = {}

    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.block_id] = scores.get(hit.block_id, 0.0) + (1.0 / (k + rank))
            if hit.block_id not in best_hit or hit.score > best_hit[hit.block_id].score:
                best_hit[hit.block_id] = hit

    ordered_ids = sorted(scores, key=lambda bid: scores[bid], reverse=True)[:top_n]
    return [
        best_hit[bid].model_copy(update={"score": round(scores[bid], 6)})
        for bid in ordered_ids
    ]


class HybridRetriever:
    """Combine vector retrieval and graph retrieval into a single ranked result."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        graph_retriever: GraphRetriever | None = None,
    ) -> None:
        self._vector_retriever = vector_retriever
        self._graph_retriever = graph_retriever

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        lists = [self._vector_retriever.retrieve(query, top_k=top_k)]
        if self._graph_retriever is not None:
            lists.append(self._graph_retriever.retrieve(query, top_k=top_k))
        return rrf_fuse(lists, top_n=top_k)

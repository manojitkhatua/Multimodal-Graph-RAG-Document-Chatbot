"""Knowledge graph interfaces and lightweight in-memory graph store (no DB)."""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from chatbot.schemas.documents import GraphEntity, GraphRelation, ParsedBlock


class GraphBuilder(Protocol):
    """Contract for extracting entities and relations from parsed blocks."""

    def extract(self, blocks: list[ParsedBlock]) -> tuple[list[GraphEntity], list[GraphRelation]]:
        """Return entities and directed relations extracted from blocks."""
        ...


class GraphStore(Protocol):
    """Contract for storing and querying knowledge graph nodes and edges."""

    def upsert(self, entities: list[GraphEntity], relations: list[GraphRelation]) -> None:
        """Insert or update entities and relations."""
        ...

    def query_neighbors(
        self,
        entity_id: str,
        limit: int = 10,
    ) -> list[tuple[GraphRelation, GraphEntity]]:
        """Return outgoing relations and neighbor entities for entity_id."""
        ...


class InMemoryKnowledgeGraph:
    """Pure-Python in-memory knowledge graph for development and testing."""

    def __init__(self) -> None:
        self._entities: dict[str, GraphEntity] = {}
        self._outgoing: dict[str, list[GraphRelation]] = defaultdict(list)

    def upsert(self, entities: list[GraphEntity], relations: list[GraphRelation]) -> None:
        for entity in entities:
            self._entities[entity.entity_id] = entity

        for relation in relations:
            existing = self._outgoing[relation.source_id]
            duplicate = any(
                r.target_id == relation.target_id and r.relation == relation.relation
                for r in existing
            )
            if not duplicate:
                existing.append(relation)

    def get_entity(self, entity_id: str) -> GraphEntity | None:
        return self._entities.get(entity_id)

    def query_neighbors(
        self,
        entity_id: str,
        limit: int = 10,
    ) -> list[tuple[GraphRelation, GraphEntity]]:
        results: list[tuple[GraphRelation, GraphEntity]] = []
        for relation in self._outgoing.get(entity_id, [])[:limit]:
            neighbor = self._entities.get(relation.target_id)
            if neighbor is not None:
                results.append((relation, neighbor))
        return results

    def stats(self) -> dict[str, int]:
        edge_count = sum(len(edges) for edges in self._outgoing.values())
        return {"entities": len(self._entities), "relations": edge_count}

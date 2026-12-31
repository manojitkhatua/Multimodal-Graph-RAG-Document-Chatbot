"""Shared data models for multimodal parsing, knowledge graphs, and retrieval."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ContentBlockType(StrEnum):
    """Supported content block types produced by multimodal parsers."""

    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    EQUATION = "equation"


class ParsedBlock(BaseModel):
    """Normalized unit extracted from a document (PDF, image, or table)."""

    block_id: str
    source_file: str
    page: int = Field(default=1, ge=1)
    block_type: ContentBlockType = ContentBlockType.TEXT
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEntity(BaseModel):
    """Node inside the knowledge graph."""

    entity_id: str
    name: str
    entity_type: str = "concept"
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphRelation(BaseModel):
    """Directed edge linking two entities inside the knowledge graph."""

    source_id: str
    target_id: str
    relation: str
    weight: float = Field(default=1.0, ge=0.0)
    properties: dict[str, Any] = Field(default_factory=dict)


class RetrievalHit(BaseModel):
    """Scored result returned by vector or hybrid retrieval."""

    block_id: str
    score: float
    text: str
    source: str
    metadata: dict[str, Any] = Field(default_factory=dict)

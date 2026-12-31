"""Unit tests for modular Graph-RAG pipeline interfaces and pure-Python helpers."""

from pathlib import Path

import pytest

from chatbot.graph import InMemoryKnowledgeGraph
from chatbot.ingestion import MinerUParser, chunk_blocks
from chatbot.ingestion.base import _extract_block_text, _map_block_type
from chatbot.retrieval import rrf_fuse
from chatbot.schemas.documents import (
    ContentBlockType,
    GraphEntity,
    GraphRelation,
    ParsedBlock,
    RetrievalHit,
)


def test_mineru_parser_raises_for_missing_file() -> None:
    parser = MinerUParser()
    with pytest.raises(FileNotFoundError):
        parser.parse(Path("data/raw/does_not_exist.pdf"), Path("data/processed"))


def test_mineru_helpers_flatten_spans_and_map_types() -> None:
    raw = [{"type": "text", "content": "Hello", "styles": []}, {"type": "text", "content": "World"}]
    assert _extract_block_text(raw) == "Hello World"
    assert _map_block_type("table_body") == ContentBlockType.TABLE
    assert _map_block_type("image_caption") == ContentBlockType.IMAGE
    assert _map_block_type("interline_equation") == ContentBlockType.EQUATION
    assert _map_block_type("paragraph_title") == ContentBlockType.TEXT


def test_chunk_blocks_splits_text_and_keeps_table_intact() -> None:
    blocks = [
        ParsedBlock(
            block_id="b1",
            source_file="doc.pdf",
            page=1,
            block_type=ContentBlockType.TEXT,
            content="a" * 25 + "\x00" + "b" * 25,
        ),
        ParsedBlock(
            block_id="t1",
            source_file="doc.pdf",
            page=2,
            block_type=ContentBlockType.TABLE,
            content="| col | val |\n| a | 1 |",
        ),
    ]
    chunks = chunk_blocks(blocks, max_chars=20, overlap_chars=5)
    assert len(chunks) > 2
    assert all("\x00" not in c.content for c in chunks)
    table_chunks = [c for c in chunks if c.block_id == "t1"]
    assert len(table_chunks) == 1
    assert table_chunks[0].block_type == ContentBlockType.TABLE


def test_in_memory_knowledge_graph_deduplicates_edges() -> None:
    graph = InMemoryKnowledgeGraph()
    e1 = GraphEntity(entity_id="e1", name="MinerU", entity_type="tool")
    e2 = GraphEntity(entity_id="e2", name="PDF", entity_type="document")
    rel = GraphRelation(source_id="e1", target_id="e2", relation="parses")

    graph.upsert([e1, e2], [rel, rel])
    assert graph.stats() == {"entities": 2, "relations": 1}

    neighbors = graph.query_neighbors("e1")
    assert len(neighbors) == 1
    assert neighbors[0][1].entity_id == "e2"


def test_rrf_fuse_boosts_items_in_multiple_lists() -> None:
    h_shared = RetrievalHit(block_id="shared", score=0.5, text="s", source="doc.pdf")
    h_vec = RetrievalHit(block_id="vec_only", score=0.9, text="v", source="doc.pdf")
    h_graph = RetrievalHit(block_id="graph_only", score=0.8, text="g", source="doc.pdf")

    fused = rrf_fuse([[h_vec, h_shared], [h_graph, h_shared]], k=60, top_n=3)
    assert fused[0].block_id == "shared"
    assert len(fused) == 3

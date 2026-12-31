"""Unit tests for cross-page entity canonicalization and graph merging."""

from __future__ import annotations

from chatbot.graph import InMemoryKnowledgeGraph, canonicalize_entity_key, merge_page_graphs
from chatbot.schemas.documents import GraphEntity, GraphRelation, PageExtractionState


def test_canonicalize_entity_key() -> None:
    assert canonicalize_entity_key("  State of Haryana! ") == "state_of_haryana"
    assert canonicalize_entity_key("Mamman  Khan") == "mamman_khan"


def test_merge_page_graphs_canonicalizes_redirects_and_deduplicates() -> None:
    p1 = PageExtractionState(
        source_file="doc.pdf",
        page=1,
        entities=[
            GraphEntity(
                entity_id="old_a1",
                name="Article 14",
                entity_type="article",
                properties={
                    "modality": "text",
                    "description": "Equality",
                    "source_components": ["P1"],
                },
            ),
            GraphEntity(
                entity_id="old_m1",
                name="Mamman Khan",
                entity_type="person",
                properties={"modality": "text", "source_components": ["P2"]},
            ),
        ],
        relations=[
            GraphRelation(
                source_id="old_m1",
                target_id="old_a1",
                relation="invokes",
                weight=1.0,
                properties={"source_components": ["P2"]},
            ),
            # Self-loop should be dropped
            GraphRelation(source_id="old_m1", target_id="old_m1", relation="self"),
        ],
    )
    p2 = PageExtractionState(
        source_file="doc.pdf",
        page=2,
        entities=[
            GraphEntity(
                entity_id="old_a2",
                name="article  14!",
                entity_type="article",
                properties={
                    "modality": "visual",
                    "description": "Equality before the law guarantee",
                    "source_components": ["IM1"],
                },
            ),
            GraphEntity(
                entity_id="old_m2",
                name="mamman khan",
                entity_type="person",
                properties={"modality": "text", "source_components": ["P1"]},
            ),
        ],
        relations=[
            # Duplicate after canonicalization should collapse into one edge
            GraphRelation(
                source_id="old_m2",
                target_id="old_a2",
                relation="INVOKES",
                weight=2.0,
                properties={"source_components": ["IM1"]},
            )
        ],
    )

    store = InMemoryKnowledgeGraph()
    entities, relations = merge_page_graphs([p1, p2], store=store)

    assert len(entities) == 2
    assert len(relations) == 1
    assert store.stats() == {"entities": 2, "relations": 1}

    art = store.get_entity("article_14")
    assert art is not None
    assert art.properties["modality"] == "mixed"
    assert art.properties["description"] == "Equality before the law guarantee"
    assert art.properties["source_pages"] == [1, 2]
    assert art.properties["source_components"] == ["p1:P1", "p2:IM1"]

    rel = relations[0]
    assert (rel.source_id, rel.target_id, rel.relation) == ("mamman_khan", "article_14", "invokes")
    assert rel.weight == 2.0
    assert rel.properties["source_pages"] == [1, 2]

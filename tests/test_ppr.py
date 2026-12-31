"""Unit tests for Query-Adaptive PPR retrieval."""

from __future__ import annotations

import pytest

from chatbot.retrieval import PPR_PRESETS, query_adaptive_ppr
from chatbot.schemas.documents import GraphEntity, GraphRelation


def _toy_graph():
    entities = {
        k: GraphEntity(entity_id=k, name=k.upper(), entity_type="concept")
        for k in ("a", "b", "c", "d")
    }
    relations = [
        GraphRelation(source_id="a", target_id="b", relation="links"),
        GraphRelation(source_id="b", target_id="c", relation="links"),
        GraphRelation(source_id="c", target_id="d", relation="links"),
    ]
    return entities, relations


def test_ppr_presets_match_paper_tables() -> None:
    assert PPR_PRESETS["local_lookup"].alpha == 0.80
    assert PPR_PRESETS["local_lookup"].h_max == 1
    assert PPR_PRESETS["multi_hop"].alpha == 0.45
    assert PPR_PRESETS["multi_hop"].h_max == 2
    assert PPR_PRESETS["document_level"].alpha == 0.20
    assert PPR_PRESETS["document_level"].n_max == 200


def test_ppr_local_vs_document_scope() -> None:
    entities, relations = _toy_graph()
    local = query_adaptive_ppr(entities, relations, {"a": 1.0}, mode="local_lookup")
    local_ids = {item["entity"].entity_id for item in local["entities"]}
    assert local_ids == {"a", "b"}

    doc = query_adaptive_ppr(entities, relations, {"a": 1.0}, mode="document_level")
    doc_ids = {item["entity"].entity_id for item in doc["entities"]}
    assert doc_ids == {"a", "b", "c", "d"}


def test_ppr_query_bias_boosts_similar_node() -> None:
    entities, relations = _toy_graph()
    q_emb = [0.0, 1.0]
    e_emb = {"a": [1.0, 0.0], "b": [0.9, 0.1], "c": [0.0, 1.0], "d": [0.0, 0.9]}
    out = query_adaptive_ppr(
        entities,
        relations,
        {"a": 1.0},
        mode="document_level",
        query_embedding=q_emb,
        entity_embeddings=e_emb,
    )
    scores = {item["entity"].entity_id: item["score"] for item in out["entities"]}
    assert scores["c"] > scores["b"]


def test_ppr_invalid_mode_raises() -> None:
    entities, relations = _toy_graph()
    with pytest.raises(ValueError):
        query_adaptive_ppr(entities, relations, {"a": 1.0}, mode="invalid")

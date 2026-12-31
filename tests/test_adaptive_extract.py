"""Unit tests for the deterministic Controller and adaptive extract-reflect loop."""

from __future__ import annotations

from pathlib import Path

from chatbot.graph import apply_graph_patch, run_adaptive_extraction
from chatbot.schemas.documents import ContentBlockType, PageExtractionState, ParsedBlock


def _sample_state() -> PageExtractionState:
    comps = [
        ParsedBlock(
            block_id="b1",
            source_file="doc.pdf",
            page=1,
            block_type=ContentBlockType.TEXT,
            content="Mamman Khan v. State of Haryana",
            metadata={"component_id": "P1"},
        ),
        ParsedBlock(
            block_id="b2",
            source_file="doc.pdf",
            page=1,
            block_type=ContentBlockType.TEXT,
            content="Criminal Appeal No. 4002 of 2025",
            metadata={"component_id": "P2"},
        ),
    ]
    return PageExtractionState(source_file="doc.pdf", page=1, components=comps)


def test_controller_validates_grounding_and_endpoints() -> None:
    patch = {
        "entity_updates": [
            {"op": "add", "name": "Mamman Khan", "type": "person", "source_components": ["P1"]},
            {"op": "add", "name": "State of Haryana", "type": "org", "source_components": ["P1"]},
            {"op": "add", "name": "Ghost Entity", "type": "person", "source_components": ["P99"]},
        ],
        "relation_updates": [
            {
                "op": "add",
                "source": "Mamman Khan",
                "target": "State of Haryana",
                "relation": "appeals_against",
                "source_components": ["P1"],
            },
            {
                "op": "add",
                "source": "Mamman Khan",
                "target": "Ghost Entity",
                "relation": "knows",
                "source_components": ["P1"],
            },
        ],
    }
    entities, relations, rejected = apply_graph_patch([], [], patch, {"P1", "P2"})
    assert len(entities) == 2
    assert len(relations) == 1
    assert rejected == 2


def test_controller_delete_cascades_relations() -> None:
    add_patch = {
        "entity_updates": [
            {"op": "add", "name": "A", "source_components": ["P1"]},
            {"op": "add", "name": "B", "source_components": ["P1"]},
        ],
        "relation_updates": [
            {
                "op": "add",
                "source": "A",
                "target": "B",
                "relation": "links",
                "source_components": ["P1"],
            }
        ],
    }
    entities, relations, rejected = apply_graph_patch([], [], add_patch, {"P1"})
    assert (len(entities), len(relations), rejected) == (2, 1, 0)

    del_patch = {"entity_updates": [{"op": "delete", "name": "A"}]}
    entities, relations, rejected = apply_graph_patch(entities, relations, del_patch, {"P1"})
    assert len(entities) == 1
    assert len(relations) == 0
    assert rejected == 0


def test_adaptive_loop_stops_early_on_stop_signal() -> None:
    responses = [
        {
            "entity_updates": [
                {"op": "add", "name": "Mamman Khan", "type": "person", "source_components": ["P1"]}
            ],
            "relation_updates": [],
        },
        {
            "summary": "P1 covered, P2 missing",
            "covered_components": ["P1"],
            "unresolved_regions": ["P2"],
            "stop_signal": 0,
        },
        {
            "entity_updates": [
                {"op": "add", "name": "Appeal 4002", "type": "case", "source_components": ["P2"]}
            ],
            "relation_updates": [],
        },
        {
            "summary": "All covered",
            "covered_components": ["P1", "P2"],
            "unresolved_regions": [],
            "stop_signal": 1,
        },
    ]
    idx = {"n": 0}

    def fake_llm(prompt: str, images=None, system_prompt=None, temperature=0.0):
        out = responses[idx["n"]]
        idx["n"] += 1
        return out

    final_state, history = run_adaptive_extraction(
        _sample_state(),
        Path("doc.pdf"),
        max_rounds=5,
        mask_output_dir=None,
        llm_json_fn=fake_llm,
    )
    assert final_state.round_num == 2
    assert len(final_state.entities) == 2
    assert final_state.feedback.stop_signal == 1
    assert len(history) == 2

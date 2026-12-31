"""Cross-page entity canonicalization and document-level knowledge graph merger."""

from __future__ import annotations

import re
from typing import Any

from chatbot.graph.base import GraphStore
from chatbot.schemas.documents import GraphEntity, GraphRelation, PageExtractionState

_CANON_RE = re.compile(r"[^a-z0-9]+")


def canonicalize_entity_key(name: str) -> str:
    """Normalize an entity display name to a deterministic canonical key."""
    return _CANON_RE.sub("_", name.strip().lower()).strip("_")


def _merge_list(existing: list[Any], incoming: list[Any]) -> list[Any]:
    seen = list(existing)
    for item in incoming:
        if item not in seen:
            seen.append(item)
    return seen


def _merge_modality(old_mod: str, new_mod: str) -> str:
    old_n = old_mod.strip().lower()
    new_n = new_mod.strip().lower()
    if not old_n:
        return new_n or "text"
    if not new_n or old_n == new_n:
        return old_n
    return "mixed"


def merge_page_graphs(
    page_states: list[PageExtractionState],
    *,
    store: GraphStore | None = None,
) -> tuple[list[GraphEntity], list[GraphRelation]]:
    """Merge page-level graphs into one canonical document-level knowledge graph.

    Canonicalizes entity names across pages, merges provenance metadata
    (``source_files``, ``source_pages``, ``source_components``), redirects
    incident relations to canonical entity IDs, drops self-loops, and removes
    duplicate directed edges.
    """
    canon_entities: dict[str, GraphEntity] = {}
    id_redirect: dict[str, str] = {}

    for state in page_states:
        for ent in state.entities:
            canon_id = canonicalize_entity_key(ent.name) or canonicalize_entity_key(ent.entity_id)
            if not canon_id:
                continue
            id_redirect[ent.entity_id] = canon_id

            raw_comps = list(ent.properties.get("source_components") or [])
            tagged_comps = [f"p{state.page}:{c}" for c in raw_comps]
            incoming_mod = str(ent.properties.get("modality", "text"))
            incoming_desc = str(ent.properties.get("description", "")).strip()

            if canon_id not in canon_entities:
                canon_entities[canon_id] = GraphEntity(
                    entity_id=canon_id,
                    name=ent.name.strip(),
                    entity_type=ent.entity_type,
                    properties={
                        "modality": incoming_mod or "text",
                        "description": incoming_desc,
                        "source_files": [state.source_file],
                        "source_pages": [state.page],
                        "source_components": sorted(set(tagged_comps)),
                    },
                )
            else:
                prev = canon_entities[canon_id]
                props = dict(prev.properties)
                props["modality"] = _merge_modality(str(props.get("modality", "")), incoming_mod)
                prev_desc = str(props.get("description", "")).strip()
                if len(incoming_desc) > len(prev_desc):
                    props["description"] = incoming_desc
                props["source_files"] = _merge_list(
                    list(props.get("source_files") or []), [state.source_file]
                )
                props["source_pages"] = sorted(
                    _merge_list(list(props.get("source_pages") or []), [state.page])
                )
                props["source_components"] = sorted(
                    _merge_list(list(props.get("source_components") or []), tagged_comps)
                )
                canon_entities[canon_id] = prev.model_copy(update={"properties": props})

    canon_relations: dict[tuple[str, str, str], GraphRelation] = {}
    for state in page_states:
        for rel in state.relations:
            src = id_redirect.get(rel.source_id, canonicalize_entity_key(rel.source_id))
            tgt = id_redirect.get(rel.target_id, canonicalize_entity_key(rel.target_id))
            label = rel.relation.strip().lower()
            if not src or not tgt or not label or src == tgt:
                continue
            if src not in canon_entities or tgt not in canon_entities:
                continue

            key = (src, tgt, label)
            raw_comps = list(rel.properties.get("source_components") or [])
            tagged_comps = [f"p{state.page}:{c}" for c in raw_comps]
            incoming_desc = str(rel.properties.get("description", "")).strip()

            if key not in canon_relations:
                canon_relations[key] = GraphRelation(
                    source_id=src,
                    target_id=tgt,
                    relation=label,
                    weight=rel.weight,
                    properties={
                        "description": incoming_desc,
                        "source_files": [state.source_file],
                        "source_pages": [state.page],
                        "source_components": sorted(set(tagged_comps)),
                    },
                )
            else:
                prev_r = canon_relations[key]
                rprops = dict(prev_r.properties)
                prev_desc = str(rprops.get("description", "")).strip()
                if len(incoming_desc) > len(prev_desc):
                    rprops["description"] = incoming_desc
                rprops["source_files"] = _merge_list(
                    list(rprops.get("source_files") or []), [state.source_file]
                )
                rprops["source_pages"] = sorted(
                    _merge_list(list(rprops.get("source_pages") or []), [state.page])
                )
                rprops["source_components"] = sorted(
                    _merge_list(list(rprops.get("source_components") or []), tagged_comps)
                )
                canon_relations[key] = prev_r.model_copy(
                    update={"weight": max(prev_r.weight, rel.weight), "properties": rprops}
                )

    entities_out = list(canon_entities.values())
    relations_out = list(canon_relations.values())

    if store is not None:
        store.upsert(entities_out, relations_out)

    return entities_out, relations_out

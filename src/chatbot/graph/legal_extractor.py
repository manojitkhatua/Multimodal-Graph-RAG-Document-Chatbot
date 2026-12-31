"""Fast deterministic legal entity and citation graph builder (all 897 PDFs in seconds)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from chatbot.graph.base import InMemoryKnowledgeGraph
from chatbot.schemas.documents import GraphEntity, GraphRelation

_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("citation_scr", "cites_scr", re.compile(r"\[\d{4}\]\s+\d+\s+S\.C\.R\.\s+\d+")),
    ("citation_insc", "cites_insc", re.compile(r"\b\d{4}\s+INSC\s+\d+\b")),
    ("citation_scc", "cites_scc", re.compile(r"\(\d{4}\)\s+\d+\s+SCC\s+\d+")),
    ("article", "references_article", re.compile(r"\bArt(?:icle)?\.?\s*(\d+[A-Z]?)\b")),
    (
        "section",
        "references_section",
        re.compile(r"\b(?:Sections?|ss?\.?)\s*(\d+[A-Z]?)\b", re.IGNORECASE),
    ),
    (
        "appeal",
        "mentions_appeal",
        re.compile(
            r"\b(?:Criminal|Civil)\s+Appeal\s+No\.?\s*\d+\s+of\s+\d{4}\b",
            re.IGNORECASE,
        ),
    ),
)

_WS_RE = re.compile(r"\s+")
_KEY_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def _norm_id(prefix: str, value: str) -> str:
    slug = _KEY_CLEAN_RE.sub("_", value.lower()).strip("_")
    return f"{prefix}:{slug}"


def build_legal_graph(
    processed_dir: Path = Path("data/processed"),
    *,
    save_path: Path | None = Path("data/processed/legal_kg.json"),
) -> InMemoryKnowledgeGraph:
    """Build a cross-document citation and statute graph from parsed .blocks.json files."""
    graph = InMemoryKnowledgeGraph()
    out_root = Path(processed_dir).resolve(strict=False)

    for json_file in sorted(out_root.glob("*.blocks.json")):
        stem = json_file.name.removesuffix(".blocks.json")
        blocks = json.loads(json_file.read_text(encoding="utf-8"))
        if not isinstance(blocks, list) or not blocks:
            continue

        full_text = "\n".join(str(b.get("content", "")) for b in blocks)
        case_id = _norm_id("case", stem)
        entities: list[GraphEntity] = [
            GraphEntity(
                entity_id=case_id,
                name=stem,
                entity_type="case_document",
                properties={
                    "source_file": f"{stem}.pdf",
                    "modality": "text",
                    "block_count": len(blocks),
                },
            )
        ]
        relations: list[GraphRelation] = []
        seen_ids: set[str] = {case_id}

        for ent_type, rel_label, pattern in _PATTERNS:
            for match in pattern.finditer(full_text):
                raw_val = match.group(1) if ent_type in {"article", "section"} else match.group(0)
                clean_val = _WS_RE.sub(" ", raw_val).strip()
                if ent_type == "article":
                    display = f"Article {clean_val}"
                elif ent_type == "section":
                    display = f"Section {clean_val}"
                else:
                    display = clean_val

                ent_id = _norm_id(ent_type, display)
                if ent_id in seen_ids:
                    continue
                seen_ids.add(ent_id)
                entities.append(
                    GraphEntity(
                        entity_id=ent_id,
                        name=display,
                        entity_type=ent_type,
                        properties={"modality": "text"},
                    )
                )
                relations.append(
                    GraphRelation(
                        source_id=case_id,
                        target_id=ent_id,
                        relation=rel_label,
                        properties={"source_file": f"{stem}.pdf"},
                    )
                )

        graph.upsert(entities, relations)

    if save_path is not None:
        target = Path(save_path).resolve(strict=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.relative_to(out_root)
        payload = {
            "stats": graph.stats(),
            "entities": [e.model_dump() for e in graph._entities.values()],
            "relations": [
                r.model_dump() for edges in graph._outgoing.values() for r in edges
            ],
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return graph


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    kg = build_legal_graph()
    dt = time.perf_counter() - t0
    print(f"LEGAL_KG_SEC={dt:.2f} STATS={kg.stats()}", flush=True)

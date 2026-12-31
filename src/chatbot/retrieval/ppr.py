"""Query-Adaptive Personalized PageRank (PPR) retrieval over knowledge graphs."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from chatbot.schemas.documents import GraphEntity, GraphRelation


@dataclass(frozen=True)
class PPRConfig:
    """Mode-specific PPR hyperparameters for narrow, medium, and broad graph search."""

    alpha: float
    beta: float
    h_max: int
    n_max: int
    top_k_entities: int
    top_k_relations: int


PPR_PRESETS: dict[str, PPRConfig] = {
    "local_lookup": PPRConfig(
        alpha=0.80, beta=0.0, h_max=1, n_max=30, top_k_entities=12, top_k_relations=12
    ),
    "multi_hop": PPRConfig(
        alpha=0.45, beta=0.3, h_max=2, n_max=100, top_k_entities=30, top_k_relations=40
    ),
    "document_level": PPRConfig(
        alpha=0.20, beta=0.6, h_max=5, n_max=200, top_k_entities=60, top_k_relations=80
    ),
}


def _cosine_non_negative(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, dot / (na * nb))


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0.0:
        return {}
    return {k: v / total for k, v in weights.items() if v > 0.0}


def load_graph_json(path: Path) -> tuple[dict[str, GraphEntity], list[GraphRelation]]:
    """Load entities and relations from a saved JSON knowledge graph (e.g. legal_kg.json)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entities = {
        item["entity_id"]: GraphEntity.model_validate(item) for item in raw.get("entities", [])
    }
    relations = [GraphRelation.model_validate(item) for item in raw.get("relations", [])]
    return entities, relations


def _build_undirected_adj(
    entities: dict[str, GraphEntity],
    relations: list[GraphRelation],
) -> dict[str, list[str]]:
    adj: dict[str, set[str]] = {eid: set() for eid in entities}
    for rel in relations:
        if rel.source_id in adj and rel.target_id in adj:
            adj[rel.source_id].add(rel.target_id)
            adj[rel.target_id].add(rel.source_id)
    return {k: sorted(v) for k, v in adj.items()}


def _expand_subgraph(
    adj: dict[str, list[str]],
    seed_ids: list[str],
    *,
    h_max: int,
    n_max: int,
) -> list[str]:
    visited: list[str] = []
    seen: set[str] = set()
    queue: deque[tuple[str, int]] = deque()

    for sid in seed_ids:
        if sid in adj and sid not in seen:
            seen.add(sid)
            visited.append(sid)
            queue.append((sid, 0))
            if len(visited) >= n_max:
                return visited

    while queue and len(visited) < n_max:
        node, depth = queue.popleft()
        if depth >= h_max:
            continue
        for nbr in adj.get(node, []):
            if nbr in seen:
                continue
            seen.add(nbr)
            visited.append(nbr)
            if len(visited) >= n_max:
                return visited
            queue.append((nbr, depth + 1))

    return visited


def query_adaptive_ppr(
    entities: dict[str, GraphEntity],
    relations: list[GraphRelation],
    seed_weights: dict[str, float],
    *,
    mode: str = "multi_hop",
    query_embedding: list[float] | None = None,
    entity_embeddings: dict[str, list[float]] | None = None,
    max_iters: int = 30,
    tol: float = 1e-6,
) -> dict[str, list]:
    """Run bounded query-adaptive PPR and select top-K graph evidence."""
    if mode not in PPR_PRESETS:
        raise ValueError(f"Unknown PPR mode '{mode}'. Choose from {sorted(PPR_PRESETS)}.")
    cfg = PPR_PRESETS[mode]
    valid_seeds = {k: v for k, v in seed_weights.items() if k in entities and v > 0.0}
    if not valid_seeds:
        return {"entities": [], "relations": []}

    adj = _build_undirected_adj(entities, relations)
    ordered_seeds = sorted(valid_seeds, key=lambda k: valid_seeds[k], reverse=True)
    candidates = _expand_subgraph(adj, ordered_seeds, h_max=cfg.h_max, n_max=cfg.n_max)
    cand_set = set(candidates)

    # Seed distribution s
    s = _normalize({k: valid_seeds[k] for k in candidates if k in valid_seeds})
    if not s:
        return {"entities": [], "relations": []}

    # Personalization vector p = (1 - beta) * s + beta * t(q)
    p = dict(s)
    if cfg.beta > 0.0 and query_embedding and entity_embeddings:
        raw_t = {
            cid: _cosine_non_negative(query_embedding, entity_embeddings[cid])
            for cid in candidates
            if cid in entity_embeddings
        }
        t = _normalize(raw_t)
        if t:
            p = {
                cid: (1.0 - cfg.beta) * s.get(cid, 0.0) + cfg.beta * t.get(cid, 0.0)
                for cid in candidates
            }
            p = _normalize(p) or dict(s)

    # Subgraph outgoing adjacency
    sub_adj = {cid: [n for n in adj.get(cid, []) if n in cand_set] for cid in candidates}

    # Power iteration: r_{t+1} = (1 - alpha) * P^T r_t + alpha * p (+ dangling mass via p)
    r: dict[str, float] = {cid: p.get(cid, 0.0) for cid in candidates}
    for _ in range(max_iters):
        dangling = sum(r[cid] for cid in candidates if not sub_adj[cid])
        next_r: dict[str, float] = {
            cid: (cfg.alpha + (1.0 - cfg.alpha) * dangling) * p.get(cid, 0.0)
            for cid in candidates
        }
        for cid in candidates:
            nbrs = sub_adj[cid]
            if not nbrs:
                continue
            share = (1.0 - cfg.alpha) * r[cid] / len(nbrs)
            for nbr in nbrs:
                next_r[nbr] += share

        diff = sum(abs(next_r[cid] - r[cid]) for cid in candidates)
        r = next_r
        if diff < tol:
            break

    top_ent_ids = sorted(candidates, key=lambda cid: r[cid], reverse=True)[: cfg.top_k_entities]
    ranked_entities = [
        {"entity": entities[cid], "score": round(r[cid], 6)} for cid in top_ent_ids
    ]

    # Rank candidate relations by connected entity PPR scores
    top_set = cand_set
    scored_rels = [
        (r.get(rel.source_id, 0.0) + r.get(rel.target_id, 0.0), rel)
        for rel in relations
        if rel.source_id in top_set and rel.target_id in top_set
    ]
    scored_rels.sort(key=lambda pair: pair[0], reverse=True)
    ranked_relations = [
        {"relation": rel, "score": round(score, 6)}
        for score, rel in scored_rels[: cfg.top_k_relations]
    ]
    return {"entities": ranked_entities, "relations": ranked_relations}

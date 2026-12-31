"""Unit tests for the local numpy-backed dense vector index."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chatbot.retrieval import LocalVectorIndex, build_vector_index


def test_local_vector_index_save_load_and_retrieve(tmp_path: Path) -> None:
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]], dtype=np.float32)
    meta = [
        {"block_id": "b1", "source_file": "a.pdf", "page": 1, "block_type": "text", "text": "a"},
        {"block_id": "b2", "source_file": "b.pdf", "page": 2, "block_type": "text", "text": "b"},
        {"block_id": "b3", "source_file": "c.pdf", "page": 3, "block_type": "text", "text": "c"},
    ]
    index = LocalVectorIndex(vectors, meta)
    index.save(tmp_path / "idx")

    loaded = LocalVectorIndex.load(tmp_path / "idx", embed_query_fn=lambda _: [1.0, 0.0])
    hits = loaded.retrieve("find alpha", top_k=2)

    assert [h.block_id for h in hits] == ["b1", "b3"]
    assert hits[0].score > hits[1].score
    assert hits[0].metadata["case_id"] == "case:a"


def test_build_vector_index_chunks_and_persists(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    proc.mkdir()
    sample = [
        {
            "block_id": "doc#p1#b0",
            "source_file": "doc.pdf",
            "page": 1,
            "block_type": "text",
            "content": "Supreme Court judgment on Article 14 equality.",
            "metadata": {},
        }
    ]
    (proc / "doc.blocks.json").write_text(json.dumps(sample), encoding="utf-8")

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]

    idx = build_vector_index(
        processed_dir=proc,
        index_dir=tmp_path / "index",
        embed_texts_fn=fake_embed,
    )
    assert len(idx.metadata) == 1
    assert idx.vectors.shape == (1, 2)
    assert (tmp_path / "index" / "vectors.npy").is_file()
    assert (tmp_path / "index" / "metadata.json").is_file()

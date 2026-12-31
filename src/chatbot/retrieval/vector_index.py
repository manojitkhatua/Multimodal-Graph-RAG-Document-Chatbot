"""Local dense vector index backed by numpy (.npy) and JSON metadata (no DB)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from chatbot.ingestion import chunk_blocks
from chatbot.schemas.documents import ParsedBlock, RetrievalHit


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def _collect_chunks(
    processed_dir: Path,
    *,
    max_files: int | None = None,
    max_chars: int = 3000,
    overlap_chars: int = 200,
) -> list[ParsedBlock]:
    files = sorted(Path(processed_dir).glob("*.blocks.json"))
    if max_files is not None:
        files = files[:max_files]

    chunks: list[ParsedBlock] = []
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            continue
        blocks = [ParsedBlock.model_validate(item) for item in raw]
        chunks.extend(chunk_blocks(blocks, max_chars=max_chars, overlap_chars=overlap_chars))
    return chunks


class LocalVectorIndex:
    """In-process cosine similarity retriever over L2-normalized numpy embeddings."""

    def __init__(
        self,
        vectors: np.ndarray,
        metadata: list[dict[str, Any]],
        *,
        embed_query_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        if len(vectors) != len(metadata):
            raise ValueError("vectors and metadata must have the same length.")
        self.vectors = _l2_normalize(vectors.astype(np.float32, copy=False))
        self.metadata = metadata
        self._embed_query_fn = embed_query_fn

    @classmethod
    def load(
        cls,
        index_dir: Path = Path("data/processed/vector_index"),
        *,
        embed_query_fn: Callable[[str], list[float]] | None = None,
    ) -> LocalVectorIndex:
        """Load vectors.npy and metadata.json from index_dir."""
        root = Path(index_dir).resolve(strict=False)
        vec_path = (root / "vectors.npy").resolve(strict=False)
        meta_path = (root / "metadata.json").resolve(strict=False)
        vec_path.relative_to(root)
        meta_path.relative_to(root)

        vectors = np.load(vec_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(vectors, metadata, embed_query_fn=embed_query_fn)

    def save(self, index_dir: Path = Path("data/processed/vector_index")) -> tuple[Path, Path]:
        """Persist vectors.npy and metadata.json strictly inside index_dir."""
        root = Path(index_dir).resolve(strict=False)
        root.mkdir(parents=True, exist_ok=True)
        vec_path = (root / "vectors.npy").resolve(strict=False)
        meta_path = (root / "metadata.json").resolve(strict=False)
        vec_path.relative_to(root)
        meta_path.relative_to(root)

        np.save(vec_path, self.vectors)
        meta_path.write_text(json.dumps(self.metadata, ensure_ascii=False), encoding="utf-8")
        return vec_path, meta_path

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Return top_k most similar chunks by cosine similarity."""
        if len(self.metadata) == 0 or top_k <= 0:
            return []

        embed_fn = self._embed_query_fn
        if embed_fn is None:
            from chatbot.llm_utils import embed_query

            embed_fn = embed_query

        q_vec = np.asarray(embed_fn(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_unit = q_vec / q_norm

        scores = self.vectors @ q_unit
        k = min(top_k, len(scores))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        hits: list[RetrievalHit] = []
        for idx in top_idx:
            item = self.metadata[int(idx)]
            hits.append(
                RetrievalHit(
                    block_id=item["block_id"],
                    score=round(float(scores[int(idx)]), 6),
                    text=item["text"],
                    source=item["source_file"],
                    metadata={
                        "page": item["page"],
                        "block_type": item["block_type"],
                        "case_id": f"case:{Path(item['source_file']).stem.lower()}",
                    },
                )
            )
        return hits


def build_vector_index(
    processed_dir: Path = Path("data/processed"),
    index_dir: Path = Path("data/processed/vector_index"),
    *,
    max_files: int | None = None,
    max_chars: int = 3000,
    overlap_chars: int = 200,
    batch_size: int = 128,
    embed_texts_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> LocalVectorIndex:
    """Chunk parsed JSON blocks, embed via Ollama (nomic-embed-text), and save index."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    chunks = _collect_chunks(
        processed_dir,
        max_files=max_files,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    if not chunks:
        raise ValueError(f"No chunks found under {processed_dir}.")

    embed_fn = embed_texts_fn
    if embed_fn is None:
        from chatbot.llm_utils import embed_texts

        embed_fn = embed_texts

    all_vectors: list[list[float]] = []
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch_texts = [c.content for c in chunks[start : start + batch_size]]
        all_vectors.extend(embed_fn(batch_texts))
        done = min(start + batch_size, total)
        if done == total or (start // batch_size + 1) % 20 == 0:
            print(f"EMBED_PROGRESS {done}/{total}", flush=True)

    metadata = [
        {
            "block_id": c.block_id,
            "source_file": c.source_file,
            "page": c.page,
            "block_type": c.block_type.value,
            "text": c.content,
        }
        for c in chunks
    ]
    index = LocalVectorIndex(np.asarray(all_vectors, dtype=np.float32), metadata)
    index.save(index_dir)
    return index


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    idx = build_vector_index()
    dt = time.perf_counter() - t0
    print(
        f"INDEX_DONE_SEC={dt:.2f} CHUNKS={len(idx.metadata)} SHAPE={idx.vectors.shape}",
        flush=True,
    )

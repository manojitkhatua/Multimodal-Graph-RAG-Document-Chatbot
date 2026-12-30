"""Document parser interfaces, MinerU adapter stub, and safe chunking helper."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from chatbot.guardrails import sanitize_untrusted_text
from chatbot.schemas.documents import ContentBlockType, ParsedBlock


class DocumentParser(Protocol):
    """Contract for multimodal document parsers."""

    def parse(self, file_path: Path, output_dir: Path) -> list[ParsedBlock]:
        """Parse a source document into normalized content blocks."""
        ...


class MinerUParser:
    """Adapter placeholder for MinerU multimodal preprocessing.

    The concrete CLI/SDK integration will be wired once the target MinerU
    repository version and configuration are confirmed.
    """

    def parse(self, file_path: Path, output_dir: Path) -> list[ParsedBlock]:
        raise NotImplementedError(
            "MinerU integration is pending the repository link and backend setup."
        )


def chunk_blocks(
    blocks: list[ParsedBlock],
    *,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[ParsedBlock]:
    """Split oversized text blocks into overlapping chunks with safe sanitization."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than max_chars.")

    chunks: list[ParsedBlock] = []
    step = max_chars - overlap_chars

    for block in blocks:
        clean_text = sanitize_untrusted_text(block.content, max_length=200_000)
        if not clean_text:
            continue

        # Keep non-text blocks (images, tables, equations) intact by default
        if block.block_type != ContentBlockType.TEXT or len(clean_text) <= max_chars:
            chunks.append(block.model_copy(update={"content": clean_text}))
            continue

        for idx, start in enumerate(range(0, len(clean_text), step)):
            piece = clean_text[start : start + max_chars].strip()
            if not piece:
                continue
            chunks.append(
                ParsedBlock(
                    block_id=f"{block.block_id}#c{idx}",
                    source_file=block.source_file,
                    page=block.page,
                    block_type=block.block_type,
                    content=piece,
                    metadata={**block.metadata, "chunk_index": idx, "parent_block_id": block.block_id},
                )
            )
            if start + max_chars >= len(clean_text):
                break

    return chunks

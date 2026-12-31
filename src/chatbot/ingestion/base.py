"""Local MinerU 4.x parser adapter and safe chunking helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from chatbot.guardrails import sanitize_untrusted_text
from chatbot.schemas.documents import ContentBlockType, ParsedBlock

_BOILERPLATE = frozenset({"header", "footer", "page_number"})
_TYPE_KEYWORDS: tuple[tuple[ContentBlockType, tuple[str, ...]], ...] = (
    (ContentBlockType.TABLE, ("table",)),
    (ContentBlockType.IMAGE, ("image", "figure", "chart", "diagram")),
    (ContentBlockType.EQUATION, ("equation", "formula")),
)


class DocumentParser(Protocol):
    """Contract for multimodal document parsers."""

    def parse(self, file_path: Path, output_dir: Path) -> list[ParsedBlock]:
        """Parse a source document into normalized content blocks."""
        ...


def _extract_block_text(content: Any) -> str:
    """Flatten MinerU inline span payloads into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(filter(None, (_extract_block_text(item) for item in content))).strip()
    if isinstance(content, dict):
        if isinstance(content.get("content"), (str, list, dict)):
            return _extract_block_text(content["content"])
        if isinstance(content.get("text"), str):
            return content["text"].strip()
        return json.dumps(content, ensure_ascii=False)
    return str(content).strip()


def _map_block_type(raw_type: str) -> ContentBlockType:
    """Map MinerU block type labels to ContentBlockType."""
    low = raw_type.strip().lower()
    for block_type, tokens in _TYPE_KEYWORDS:
        if any(tok in low for tok in tokens):
            return block_type
    return ContentBlockType.TEXT


class MinerUParser:
    """Local MinerU 4.x adapter (zero remote API calls, lazy warm instance)."""

    def __init__(
        self,
        *,
        tier: str = "flash",
        parse_mode: str = "auto",
        image_analysis: bool = False,
        skip_boilerplate: bool = True,
        save_json: bool = True,
    ) -> None:
        self.tier = tier
        self.parse_mode = parse_mode
        self.image_analysis = image_analysis
        self.skip_boilerplate = skip_boilerplate
        self.save_json = save_json
        self._native: Any = None

    def _get_native(self) -> Any:
        if self._native is None:
            from mineru.parser import MinerUParser as NativeMinerUParser

            self._native = NativeMinerUParser(
                tier=self.tier,  # type: ignore[arg-type]
                parse_mode=self.parse_mode,  # type: ignore[arg-type]
                image_analysis=self.image_analysis,
            )
        return self._native

    def parse(self, file_path: Path, output_dir: Path) -> list[ParsedBlock]:
        """Parse a local file into normalized ParsedBlock items."""
        source = Path(file_path)
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")

        result = self._get_native().parse(source)
        blocks: list[ParsedBlock] = []

        for page_num, page in enumerate(result.middle_json.pages, start=1):
            for raw_block in getattr(page, "blocks", []):
                data = raw_block.model_dump()
                raw_type = str(data.get("type", "text"))
                if self.skip_boilerplate and raw_type.lower() in _BOILERPLATE:
                    continue

                clean_text = sanitize_untrusted_text(
                    _extract_block_text(data.get("content")), max_length=200_000
                )
                if not clean_text:
                    continue

                idx = data.get("index", len(blocks))
                blocks.append(
                    ParsedBlock(
                        block_id=f"{source.stem}#p{page_num}#b{idx}",
                        source_file=source.name,
                        page=page_num,
                        block_type=_map_block_type(raw_type),
                        content=clean_text,
                        metadata={
                            "mineru_type": raw_type,
                            "bbox": list(data["bbox"]) if data.get("bbox") else None,
                            "index": idx,
                            "anchor": data.get("anchor"),
                            "continues_prev": bool(data.get("continues_prev", False)),
                        },
                    )
                )

        if self.save_json:
            out_dir = Path(output_dir).resolve(strict=False)
            out_dir.mkdir(parents=True, exist_ok=True)
            target = (out_dir / f"{source.stem}.blocks.json").resolve(strict=False)
            target.relative_to(out_dir)
            payload = [b.model_dump(mode="json") for b in blocks]
            target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        return blocks


def chunk_blocks(
    blocks: list[ParsedBlock],
    *,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[ParsedBlock]:
    """Split oversized text blocks into overlapping, sanitized chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than max_chars.")

    chunks: list[ParsedBlock] = []
    step = max_chars - overlap_chars

    for block in blocks:
        text = sanitize_untrusted_text(block.content, max_length=200_000)
        if not text:
            continue
        if block.block_type != ContentBlockType.TEXT or len(text) <= max_chars:
            chunks.append(block.model_copy(update={"content": text}))
            continue

        for idx, start in enumerate(range(0, len(text), step)):
            piece = text[start : start + max_chars].strip()
            if piece:
                chunks.append(
                    ParsedBlock(
                        block_id=f"{block.block_id}#c{idx}",
                        source_file=block.source_file,
                        page=block.page,
                        block_type=block.block_type,
                        content=piece,
                        metadata={
                            **block.metadata,
                            "chunk_index": idx,
                            "parent_block_id": block.block_id,
                        },
                    )
                )
            if start + max_chars >= len(text):
                break

    return chunks

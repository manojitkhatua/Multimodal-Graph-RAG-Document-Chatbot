"""Set-of-Marks (SoM) page annotation and initial page extraction state."""

from __future__ import annotations

from pathlib import Path

from chatbot.schemas.documents import ContentBlockType, PageExtractionState, ParsedBlock

_PREFIX: dict[ContentBlockType, str] = {
    ContentBlockType.TEXT: "P",
    ContentBlockType.TABLE: "T",
    ContentBlockType.IMAGE: "IM",
    ContentBlockType.EQUATION: "EQ",
}

_COLORS: dict[ContentBlockType, tuple[int, int, int]] = {
    ContentBlockType.TEXT: (37, 99, 235),      # blue
    ContentBlockType.TABLE: (220, 38, 38),     # red
    ContentBlockType.IMAGE: (22, 163, 74),     # green
    ContentBlockType.EQUATION: (147, 51, 234), # purple
}


def assign_component_ids(blocks: list[ParsedBlock]) -> list[ParsedBlock]:
    """Attach component IDs (P1, T1, IM1, EQ1, ...) inside metadata."""
    counts: dict[ContentBlockType, int] = {}
    tagged: list[ParsedBlock] = []
    for block in blocks:
        n = counts.get(block.block_type, 0) + 1
        counts[block.block_type] = n
        cid = f"{_PREFIX[block.block_type]}{n}"
        tagged.append(
            block.model_copy(update={"metadata": {**block.metadata, "component_id": cid}})
        )
    return tagged


def render_annotated_page(
    pdf_path: Path,
    page_num: int,
    components: list[ParsedBlock],
    output_path: Path,
    *,
    scale: float = 2.0,
    masked_ids: set[str] | None = None,
) -> Path:
    """Render one PDF page with SoM bounding boxes/IDs and optional covered masks."""
    import pypdfium2 as pdfium
    from PIL import ImageDraw

    source = Path(pdf_path)
    if not source.is_file():
        raise FileNotFoundError(f"PDF not found: {source}")

    doc = pdfium.PdfDocument(str(source))
    try:
        if page_num < 1 or page_num > len(doc):
            raise ValueError(f"Page {page_num} out of range (1..{len(doc)}).")
        page = doc[page_num - 1]
        try:
            bitmap = page.render(scale=scale)
            image = bitmap.to_pil().convert("RGB")
        finally:
            page.close()
    finally:
        doc.close()

    draw = ImageDraw.Draw(image)
    width, height = image.size
    masked = masked_ids or set()

    for block in components:
        bbox = block.metadata.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (
            max(0, int(bbox[0] * width)),
            max(0, int(bbox[1] * height)),
            min(width, int(bbox[2] * width)),
            min(height, int(bbox[3] * height)),
        )
        cid = str(block.metadata.get("component_id") or block.block_id)
        if cid in masked:
            draw.rectangle([x1, y1, x2, y2], fill=(225, 225, 225), outline=(140, 140, 140), width=2)
            draw.text((x1 + 4, y1 + 4), f"{cid} (covered)", fill=(80, 80, 80))
            continue

        color = _COLORS[block.block_type]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label_w = max(26, len(cid) * 8 + 8)
        tag_y = max(0, y1 - 16)
        draw.rectangle([x1, tag_y, min(width, x1 + label_w), tag_y + 16], fill=color)
        draw.text((x1 + 4, tag_y + 2), cid, fill=(255, 255, 255))

    target = Path(output_path).resolve(strict=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.relative_to(target.parent)
    image.save(target, format="PNG")
    return target


def init_page_state(
    pdf_path: Path,
    all_blocks: list[ParsedBlock],
    page_num: int,
    output_dir: Path,
    *,
    scale: float = 2.0,
) -> PageExtractionState:
    """Create initial page extraction state: SoM image + empty graph + empty feedback."""
    source = Path(pdf_path)
    page_blocks = [b for b in all_blocks if b.page == page_num]
    components = assign_component_ids(page_blocks)

    out_dir = Path(output_dir).resolve(strict=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = (out_dir / f"{source.stem}_p{page_num}.png").resolve(strict=False)
    img_path.relative_to(out_dir)

    render_annotated_page(source, page_num, components, img_path, scale=scale)
    return PageExtractionState(
        source_file=source.name,
        page=page_num,
        components=components,
        annotated_image_path=str(img_path),
    )

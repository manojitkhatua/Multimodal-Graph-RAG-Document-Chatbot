"""Upload safety checks: filename sanitization, allowlists, size limits, and path containment."""

from __future__ import annotations

import re
from pathlib import Path

ALLOWED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt", ".md", ".csv", ".xlsx"}
)
DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Normalize a raw user filename into a safe single-segment filename."""
    if not isinstance(filename, str) or "\x00" in filename:
        raise ValueError("Invalid filename.")

    raw = filename.strip()
    if not raw or ".." in raw or "/" in raw or "\\" in raw:
        raise ValueError("Filename contains invalid path characters.")

    name = Path(raw).name
    if not name or name.startswith("."):
        raise ValueError("Hidden or empty filenames are not allowed.")

    path = Path(name)
    stem = _SAFE_STEM_RE.sub("_", path.stem).strip("._-")
    suffix = path.suffix.lower()

    if not stem or not suffix:
        raise ValueError("Filename must include a valid name and extension.")

    return f"{stem}{suffix}"


def validate_upload_size(size_bytes: int, max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> None:
    """Ensure uploaded file size is positive and within the configured limit."""
    if size_bytes < 0:
        raise ValueError("Upload size cannot be negative.")
    if size_bytes == 0:
        raise ValueError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise ValueError(f"Uploaded file exceeds maximum size of {max_bytes} bytes.")


def resolve_safe_upload_path(
    filename: str,
    base_dir: Path,
    *,
    size_bytes: int | None = None,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    allowed_extensions: frozenset[str] = ALLOWED_UPLOAD_EXTENSIONS,
) -> Path:
    """Validate upload metadata and return a resolved path strictly inside base_dir."""
    safe_name = sanitize_filename(filename)
    suffix = Path(safe_name).suffix.lower()

    if suffix not in allowed_extensions:
        raise ValueError(f"File extension '{suffix}' is not allowed.")

    if size_bytes is not None:
        validate_upload_size(size_bytes, max_bytes=max_bytes)

    resolved_base = base_dir.resolve(strict=False)
    target = (resolved_base / safe_name).resolve(strict=False)

    try:
        target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError("Resolved upload path escapes the allowed directory.") from exc

    return target

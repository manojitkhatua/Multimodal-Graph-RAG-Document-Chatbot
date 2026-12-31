"""Input validation and prompt-injection checks for user queries and untrusted text."""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_MAX_QUERY_LENGTH = 2000
DEFAULT_MAX_UNTRUSTED_LENGTH = 20_000

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules|messages)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"\b(reveal|show|print|dump|leak|output)\s+(me\s+)?(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions|developer\s+message|api\s+keys?|secrets?|\.env)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_attempt",
        re.compile(
            r"\b(jailbreak|bypass\s+(all\s+)?(safety|guardrails|filters|rules)|act\s+as\s+(dan|unrestricted|root))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_delimiter_injection",
        re.compile(
            r"(<\|im_start\|>|<\|system\|>|<\|endoftext\|>|###\s*system\s*:)",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class GuardResult:
    """Structured outcome returned by guardrail checks."""

    allowed: bool
    value: str
    reason: str = ""
    flags: tuple[str, ...] = ()


def sanitize_untrusted_text(text: str, max_length: int = DEFAULT_MAX_UNTRUSTED_LENGTH) -> str:
    """Clean untrusted document, OCR, or table text without executing instructions."""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = cleaned.strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]
    return cleaned


def validate_chat_query(
    query: str,
    max_length: int = DEFAULT_MAX_QUERY_LENGTH,
) -> GuardResult:
    """Validate and sanitize an incoming chat query."""
    if not isinstance(query, str):
        return GuardResult(allowed=False, value="", reason="Query must be a string.")

    cleaned = _CONTROL_CHARS_RE.sub("", query).strip()
    if not cleaned:
        return GuardResult(allowed=False, value="", reason="Query cannot be empty.")

    if len(cleaned) > max_length:
        return GuardResult(
            allowed=False,
            value="",
            reason=f"Query exceeds maximum length of {max_length} characters.",
            flags=("max_length_exceeded",),
        )

    matched_flags: list[str] = []
    for label, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            matched_flags.append(label)

    if matched_flags:
        return GuardResult(
            allowed=False,
            value="",
            reason="Query blocked by prompt-injection guardrail.",
            flags=tuple(matched_flags),
        )

    return GuardResult(allowed=True, value=cleaned)

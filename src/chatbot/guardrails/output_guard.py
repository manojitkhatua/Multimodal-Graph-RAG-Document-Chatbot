"""Output redaction for secrets, credentials, and common PII patterns."""

from __future__ import annotations

import re

from chatbot.guardrails.input_guard import GuardResult

_REDACTION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "api_key",
        re.compile(
            r"\b(sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})\b"
        ),
        "[REDACTED_SECRET]",
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b", re.IGNORECASE),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
]


def redact_sensitive_output(text: str) -> GuardResult:
    """Mask secrets, tokens, emails, and phone numbers in outgoing responses."""
    redacted = text
    flags: list[str] = []

    for label, pattern, replacement in _REDACTION_RULES:
        updated, count = pattern.subn(replacement, redacted)
        if count > 0:
            flags.append(label)
            redacted = updated

    return GuardResult(allowed=True, value=redacted, flags=tuple(flags))

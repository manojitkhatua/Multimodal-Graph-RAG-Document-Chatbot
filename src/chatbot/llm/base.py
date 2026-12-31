"""Vendor-neutral interfaces for multimodal LLMs and embedding models."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class MultimodalLLM(Protocol):
    """Contract for text and image capable LLM/VLM providers."""

    def generate(
        self,
        prompt: str,
        images: list[Path] | None = None,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Generate a response from a prompt and optional image paths."""
        ...


class EmbeddingModel(Protocol):
    """Contract for text/chunk embedding models."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return dense vector embeddings for each input text."""
        ...

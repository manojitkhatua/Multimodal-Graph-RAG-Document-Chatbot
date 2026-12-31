"""Direct helper functions for calling local Ollama LLM, VLM, and embeddings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from chatbot.bootstrap import get_container
from chatbot.llm.ollama import OllamaMultimodalLLM

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_json_fence(raw: str) -> str:
    """Remove optional Markdown code fences around JSON text."""
    text = raw.strip()
    match = _JSON_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def generate_text(prompt: str,*,
    system_prompt: str | None = None,
    temperature: float = 0.0,
) -> str:
    """Generate a text-only response via the configured local MLLM."""
    return get_container().llm.generate(
        prompt,
        images=None,
        system_prompt=system_prompt,
        temperature=temperature,
        json_mode=False,
    )


def generate_with_images(
    prompt: str,
    images: list[Path],
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
) -> str:
    """Generate a multimodal response from text plus one or more image paths."""
    return get_container().llm.generate(
        prompt,
        images=images,
        system_prompt=system_prompt,
        temperature=temperature,
        json_mode=False,
    )


def generate_json(
    prompt: str,
    *,
    images: list[Path] | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Generate and parse a JSON object response (for extract, reflect, and analyze tasks)."""
    raw = get_container().llm.generate(
        prompt,
        images=images,
        system_prompt=system_prompt,
        temperature=temperature,
        json_mode=True,
    )
    cleaned = _strip_json_fence(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        from json_repair import loads as repair_loads

        parsed = repair_loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}.")
    return parsed


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Compute embeddings for a batch of texts using the configured embedding model."""
    return get_container().embedding_model.embed_texts(texts)


def embed_query(query: str) -> list[float]:
    """Compute the embedding vector for a single search query."""
    vectors = embed_texts([query])
    if not vectors:
        raise RuntimeError("Embedding model returned no vector for query.")
    return vectors[0]


def check_ollama_models() -> dict[str, Any]:
    """Check local Ollama availability and whether configured models are installed."""
    container = get_container()
    settings = container.settings
    llm = container.llm

    if not isinstance(llm, OllamaMultimodalLLM):
        return {
            "provider": settings.llm_provider,
            "available": False,
            "error": "Configured LLM is not an OllamaMultimodalLLM instance.",
        }

    installed = llm.list_models()
    installed_set = set(installed)

    def _has_model(target: str) -> bool:
        return target in installed_set or f"{target}:latest" in installed_set

    return {
        "provider": "ollama",
        "base_url": settings.ollama_base_url,
        "installed_models": installed,
        "vlm_model": settings.ollama_vlm_model,
        "vlm_ready": _has_model(settings.ollama_vlm_model),
        "embed_model": settings.ollama_embed_model,
        "embed_ready": _has_model(settings.ollama_embed_model),
    }

"""Convenience entry points for calling local Ollama LLM, VLM, and embeddings."""

from chatbot.llm_utils.client import (
    check_ollama_models,
    embed_query,
    embed_texts,
    generate_json,
    generate_text,
    generate_with_images,
)

__all__ = [
    "check_ollama_models",
    "embed_query",
    "embed_texts",
    "generate_json",
    "generate_text",
    "generate_with_images",
]

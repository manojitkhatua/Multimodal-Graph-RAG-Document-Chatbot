"""LLM and VLM provider wrappers."""

from chatbot.llm.base import EmbeddingModel, MultimodalLLM
from chatbot.llm.ollama import OllamaEmbeddingModel, OllamaMultimodalLLM

__all__ = [
    "EmbeddingModel",
    "MultimodalLLM",
    "OllamaEmbeddingModel",
    "OllamaMultimodalLLM",
]

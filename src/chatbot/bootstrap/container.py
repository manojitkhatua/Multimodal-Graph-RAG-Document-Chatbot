"""Application service container initialized from one central place."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from chatbot.config import Settings, get_settings
from chatbot.graph import GraphStore, InMemoryKnowledgeGraph
from chatbot.ingestion import DocumentParser, MinerUParser
from chatbot.llm import (
    EmbeddingModel,
    MultimodalLLM,
    OllamaEmbeddingModel,
    OllamaMultimodalLLM,
)


@dataclass
class AppContainer:
    """Holds shared initialized dependencies used across API routes and services."""

    settings: Settings
    parser: DocumentParser
    graph_store: GraphStore
    llm: MultimodalLLM
    embedding_model: EmbeddingModel

    def ensure_data_dirs(self) -> None:
        """Create local raw/processed directories if they do not exist yet."""
        self.settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
        self.settings.data_processed_dir.mkdir(parents=True, exist_ok=True)


def build_container(settings: Settings | None = None) -> AppContainer:
    """Construct a fresh AppContainer from runtime settings."""
    cfg = settings or get_settings()
    return AppContainer(
        settings=cfg,
        parser=MinerUParser(),
        graph_store=InMemoryKnowledgeGraph(),
        llm=OllamaMultimodalLLM(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_vlm_model,
            num_ctx=cfg.ollama_num_ctx,
            timeout_sec=cfg.ollama_timeout_sec,
        ),
        embedding_model=OllamaEmbeddingModel(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_embed_model,
            timeout_sec=cfg.ollama_timeout_sec,
        ),
    )


@lru_cache
def get_container() -> AppContainer:
    """Return the cached global AppContainer for direct calls from endpoints."""
    return build_container()

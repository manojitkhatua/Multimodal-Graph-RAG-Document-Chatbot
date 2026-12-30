"""Application service container initialized from one central place."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from chatbot.config import Settings, get_settings
from chatbot.graph import GraphStore, InMemoryKnowledgeGraph
from chatbot.ingestion import DocumentParser, MinerUParser


@dataclass
class AppContainer:
    """Holds shared initialized dependencies used across API routes and services."""

    settings: Settings
    parser: DocumentParser
    graph_store: GraphStore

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
    )


@lru_cache
def get_container() -> AppContainer:
    """Return the cached global AppContainer for direct calls from endpoints."""
    return build_container()

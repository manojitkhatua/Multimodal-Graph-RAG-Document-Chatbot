"""Application service container initialized from one central place."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from chatbot.config import Settings, get_settings
from chatbot.graph import GraphStore, InMemoryKnowledgeGraph
from chatbot.ingestion import DocumentParser, MinerUParser
from chatbot.llm import (
    EmbeddingModel,
    MultimodalLLM,
    OllamaEmbeddingModel,
    OllamaMultimodalLLM,
)
from chatbot.retrieval import LocalVectorIndex, load_graph_json
from chatbot.schemas.documents import GraphEntity, GraphRelation


@dataclass
class AppContainer:
    """Holds shared initialized dependencies used across API routes and services."""

    settings: Settings
    parser: DocumentParser
    graph_store: GraphStore
    llm: MultimodalLLM
    embedding_model: EmbeddingModel
    _vector_index: LocalVectorIndex | None = field(default=None, repr=False)
    _legal_graph: tuple[dict[str, GraphEntity], list[GraphRelation]] | None = field(
        default=None, repr=False
    )

    def ensure_data_dirs(self) -> None:
        """Create local raw/processed directories if they do not exist yet."""
        self.settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
        self.settings.data_processed_dir.mkdir(parents=True, exist_ok=True)

    def raw_dir(self) -> Path:
        """Resolve data/raw safely even when launched from a subdirectory."""
        configured = self.settings.data_raw_dir
        if configured.is_absolute() or configured.exists():
            return configured
        repo_root = Path(__file__).resolve().parents[3]
        candidate = repo_root / configured
        return candidate if candidate.exists() else configured

    def processed_dir(self) -> Path:
        """Resolve data/processed safely even when launched from a subdirectory."""
        configured = self.settings.data_processed_dir
        if configured.is_absolute() or configured.exists():
            return configured
        repo_root = Path(__file__).resolve().parents[3]
        candidate = repo_root / configured
        return candidate if candidate.exists() else configured

    def get_vector_index(self) -> LocalVectorIndex:
        """Lazily load the local numpy vector index from data/processed/vector_index."""
        if self._vector_index is None:
            index_dir = self.processed_dir() / "vector_index"
            self._vector_index = LocalVectorIndex.load(index_dir)
        return self._vector_index

    def get_legal_graph(self) -> tuple[dict[str, GraphEntity], list[GraphRelation]]:
        """Lazily load the persisted JSON knowledge graph from data/processed."""
        if self._legal_graph is None:
            graph_path = self.processed_dir() / "legal_kg.json"
            self._legal_graph = load_graph_json(graph_path)
        return self._legal_graph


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

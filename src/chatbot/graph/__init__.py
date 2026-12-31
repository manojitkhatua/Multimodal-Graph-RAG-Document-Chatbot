"""Entity and relation extraction plus graph store integration."""

from chatbot.graph.adaptive_extract import apply_graph_patch, run_adaptive_extraction
from chatbot.graph.base import GraphBuilder, GraphStore, InMemoryKnowledgeGraph
from chatbot.graph.legal_extractor import build_legal_graph
from chatbot.graph.merger import canonicalize_entity_key, merge_page_graphs

__all__ = [
    "GraphBuilder",
    "GraphStore",
    "InMemoryKnowledgeGraph",
    "apply_graph_patch",
    "build_legal_graph",
    "canonicalize_entity_key",
    "merge_page_graphs",
    "run_adaptive_extraction",
]

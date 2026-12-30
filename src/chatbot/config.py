"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Multimodal Graph-RAG Document Chatbot"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    api_host: str = "127.0.0.1"
    api_port: int = 8000

    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")

    max_query_length: int = 2000
    max_upload_size_bytes: int = 10 * 1024 * 1024

    # Stack selections (100% local setup)
    parser_backend: str = "mineru"
    rag_framework: str = "llamaindex"
    vector_store_backend: str = "placeholder"
    graph_store_backend: str = "in_memory"
    llm_provider: str = "ollama"
    device: str = "cuda"

    # Local Ollama settings
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_vlm_model: str = "qwen3.5:4b"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_num_ctx: int = 4096
    ollama_timeout_sec: int = 120


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

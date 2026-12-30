"""Server initialization and FastAPI lifespan hooks."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from chatbot.bootstrap.container import AppContainer, get_container
from chatbot.logging import setup_logging

logger = logging.getLogger(__name__)


def initialize_app() -> AppContainer:
    """Initialize logging and return the shared application container."""
    container = get_container()
    setup_logging(container.settings.log_level)
    return container


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Run startup initialization and clean shutdown hooks for the API server."""
    container = initialize_app()
    container.ensure_data_dirs()
    app.state.container = container
    logger.info(
        "Server started: %s v%s (parser=%s, framework=%s, graph=%s)",
        container.settings.app_name,
        container.settings.app_version,
        container.settings.parser_backend,
        container.settings.rag_framework,
        container.settings.graph_store_backend,
    )
    yield
    logger.info("Server shutting down: %s", container.settings.app_name)

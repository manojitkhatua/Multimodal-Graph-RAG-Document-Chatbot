"""FastAPI application entry point."""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from chatbot.api.routes import router as api_router
from chatbot.bootstrap import initialize_app, lifespan
from chatbot.schemas.models import HealthResponse

_UI_HTML_PATH = Path(__file__).parent / "api" / "ui.html"


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    container = initialize_app()
    settings = container.settings

    logger = logging.getLogger(__name__)
    app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
    app.state.container = container

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def chat_ui() -> HTMLResponse:
        return HTMLResponse(_UI_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app=settings.app_name,
            version=settings.app_version,
        )

    app.include_router(api_router, prefix="/api/v1")
    logger.info("Initialized %s v%s", settings.app_name, settings.app_version)
    return app


app = create_app()

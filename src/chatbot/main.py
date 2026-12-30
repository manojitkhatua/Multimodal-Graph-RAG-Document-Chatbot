"""FastAPI application entry point."""

import logging

from fastapi import FastAPI

from chatbot.api.routes import router as api_router
from chatbot.bootstrap import initialize_app, lifespan
from chatbot.schemas.models import HealthResponse


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    container = initialize_app()
    settings = container.settings

    logger = logging.getLogger(__name__)
    app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
    app.state.container = container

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

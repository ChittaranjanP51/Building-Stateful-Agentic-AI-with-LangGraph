"""FastAPI application: exposes the LangGraph agents as HTTP microservices.

Run with:  uv run content-engine-api        (or)
           uv run uvicorn content_engine.api.main:app --reload
"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from content_engine import __version__
from content_engine.api.routes import router
from content_engine.config import get_settings
from content_engine.llm import (
    PROVIDER_CONNECTION_ERRORS,
    PROVIDER_STATUS_ERRORS,
    PROVIDERS,
    MissingAPIKeyError,
    default_model,
)

logger = logging.getLogger("content_engine")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    settings = get_settings()
    provider = settings.provider
    logger.info("LLM: %s / %s", PROVIDERS[provider].label, default_model(provider))
    if settings.langsmith_tracing:
        logger.info("LangSmith tracing ON (project: %s)", settings.langsmith_project)
    else:
        logger.info("LangSmith tracing OFF (set LANGSMITH_TRACING=true to enable)")
    key_env = PROVIDERS[provider].key_env
    if key_env and not getattr(settings, key_env.lower()):
        logger.warning("%s is not set; agent endpoints will return 503.", key_env)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Content Generation Engine",
        description="Multi-agent content generation with LangGraph, served by FastAPI.",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.exception_handler(MissingAPIKeyError)
    async def missing_key(_: Request, exc: MissingAPIKeyError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    async def provider_error(_: Request, exc: Exception) -> JSONResponse:
        message = getattr(exc, "message", str(exc))
        logger.error("LLM provider error %s: %s", getattr(exc, "status_code", "?"), message)
        return JSONResponse(status_code=502, content={"detail": f"LLM provider error: {message}"})

    async def provider_unreachable(_: Request, exc: Exception) -> JSONResponse:
        logger.error("LLM provider unreachable: %s", exc)
        return JSONResponse(
            status_code=502, content={"detail": "Could not reach the LLM provider."}
        )

    for error in PROVIDER_STATUS_ERRORS:
        app.add_exception_handler(error, provider_error)
    for error in PROVIDER_CONNECTION_ERRORS:
        app.add_exception_handler(error, provider_unreachable)

    return app


app = create_app()


def run() -> None:
    """Entry point for the ``content-engine-api`` console script."""
    import uvicorn

    settings = get_settings()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("content_engine.api.main:app", host=settings.api_host, port=settings.api_port)

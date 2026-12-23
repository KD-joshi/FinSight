"""FastAPI application entry point for FinSight."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from finsight.api.dependencies import init_app_state
from finsight.api.routes import router as chat_router
from finsight.config import settings
from finsight.utils.logging import configure_logging, request_id_var

configure_logging(json_logs=True)
logger = logging.getLogger(__name__)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Attach a correlation ``X-Request-ID`` header and logging context."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    stack = await init_app_state(app)
    try:
        yield
    finally:
        await stack.aclose()


app = FastAPI(
    title="FinSight API",
    description="Agentic RAG for General Financial Research & SEC Filings",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
)

app.include_router(chat_router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    req_id = str(getattr(request.state, "request_id", uuid.uuid4()))
    logger.exception("Unhandled API error [request_id=%s]", req_id)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": {"message": "Internal server error", "request_id": req_id}},
    )


@app.get("/health", tags=["system"])
async def health_check():
    """Liveness check."""
    return {"status": "ok", "service": "FinSight API"}


@app.get("/ready", tags=["system"])
async def readiness_check(request: Request):
    """Readiness check verifying PostgreSQL, Redis, and Pinecone config."""
    checks: dict[str, bool] = {
        "pinecone_configured": settings.has_pinecone_config(),
        "postgres": False,
        "redis": False,
    }
    db = getattr(request.app.state, "db", None)
    if db is not None:
        try:
            checks["postgres"] = await db.ping()
        except Exception:
            checks["postgres"] = False

    redis_client = getattr(request.app.state, "redis_client", None)
    if redis_client is not None:
        try:
            checks["redis"] = bool(await asyncio.to_thread(redis_client.ping))
        except Exception:
            checks["redis"] = False

    ready = all(checks.values())
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"ready": ready, "checks": checks},
    )


def run() -> None:
    """Start the FastAPI development server."""
    import uvicorn

    logger.info("Starting FinSight API on port 8000...")
    uvicorn.run("finsight.api.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()

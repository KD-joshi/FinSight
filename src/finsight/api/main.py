"""FastAPI application entry point for FinSight."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from finsight.api.routes import router as chat_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="FinSight API",
    description="Agentic RAG for General Financial Research & SEC Filings",
    version="0.2.0",
)

# NOTE: CORS origins and credentials will be hardened from env config in Phase 2.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)


@app.get("/health", tags=["system"])
async def health_check():
    """Simple health check endpoint to verify the API is running."""
    return {"status": "ok", "service": "FinSight API"}


def run() -> None:
    """Start the FastAPI development server."""
    import uvicorn

    logger.info("Starting FinSight API on port 8000...")
    uvicorn.run("finsight.api.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()

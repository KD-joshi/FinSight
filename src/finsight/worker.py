"""ARQ background worker for async document parsing and Pinecone ingestion."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from arq.connections import RedisSettings

from finsight.config import settings
from finsight.db import Database
from finsight.ingestion.document_processor import chunk_document
from finsight.ingestion.llama_parser import get_llama_api_key, parse_file_to_markdown
from finsight.ingestion.vector_store import ingest_documents
from finsight.utils.query_cache import query_cache

logger = logging.getLogger(__name__)


async def _parse_and_ingest_sync(
    *,
    file_path: str,
    filename: str,
    namespace: str,
) -> int:
    """Run blocking LlamaCloud parsing + chunking + Pinecone upsert off the event loop."""
    if not get_llama_api_key():
        raise RuntimeError("LLAMA_CLOUD_API_KEY / LLAMA_PARSE_API_KEY is not configured.")

    markdown_text = await asyncio.to_thread(parse_file_to_markdown, file_path)
    if not markdown_text.strip():
        raise ValueError("Failed to extract text from the uploaded document.")

    metadata = {"source": filename, "title": filename, "type": "user_upload"}
    chunks = await asyncio.to_thread(chunk_document, markdown_text, metadata=metadata)
    if not chunks:
        raise ValueError("No text chunks produced from the uploaded document.")

    total = await asyncio.to_thread(ingest_documents, chunks, namespace)
    await asyncio.to_thread(query_cache.bump_scope_revision, namespace)
    return total


async def ingest_uploaded_document(
    ctx: dict[str, Any],
    *,
    job_id: str,
    tenant_id: str,
    thread_id: str,
    namespace: str,
    file_path: str,
    filename: str,
) -> dict[str, Any]:
    """ARQ task that parses a staged upload, embeds into Pinecone, and updates Postgres."""
    db: Database = ctx["db"]
    await db.update_job(job_id=job_id, status="running")
    try:
        chunks_ingested = await _parse_and_ingest_sync(
            file_path=file_path,
            filename=filename,
            namespace=namespace,
        )
        await db.update_job(
            job_id=job_id,
            status="completed",
            chunks_ingested=chunks_ingested,
            error=None,
        )
        logger.info("Job %s completed (%d chunks ingested for %s).", job_id, chunks_ingested, filename)
        return {"job_id": job_id, "status": "completed", "chunks_ingested": chunks_ingested}
    except Exception as exc:
        logger.exception("Ingestion job %s failed for %s.", job_id, filename)
        await db.update_job(job_id=job_id, status="failed", error="Document ingestion failed.")
        return {"job_id": job_id, "status": "failed", "error": type(exc).__name__}
    finally:
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                logger.warning("Could not delete staging file %s", file_path)


async def startup(ctx: dict[str, Any]) -> None:
    db = Database()
    await db.connect()
    ctx["db"] = db
    logger.info("ARQ worker started.")


async def shutdown(ctx: dict[str, Any]) -> None:
    db: Database | None = ctx.get("db")
    if db is not None:
        await db.close()
    logger.info("ARQ worker stopped.")


class WorkerSettings:
    functions = [ingest_uploaded_document]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    max_jobs = 4
    job_timeout = 300

"""Pinecone Cloud vector store with cached clients and deterministic chunk IDs."""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any

from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore

from finsight.config import settings
from finsight.utils.embeddings import get_embeddings
from finsight.utils.query_cache import query_cache

logger = logging.getLogger(__name__)

_UPSERT_BATCH_SIZE: int = 64
_STORE_CACHE_LOCK = threading.Lock()
_STORE_CACHE: dict[tuple[str, str], PineconeVectorStore] = {}


def make_chunk_id(source_id: str, version: str, chunk_index: int) -> str:
    """Return a deterministic SHA-256 vector ID for idempotent upserts."""
    raw = f"{source_id}:{version}:{chunk_index}".encode()
    return hashlib.sha256(raw).hexdigest()[:48]


def _derive_source_id(doc: Document) -> str:
    meta = doc.metadata or {}
    return str(
        meta.get("source_id")
        or meta.get("accession_number")
        or meta.get("source")
        or meta.get("source_file")
        or hashlib.sha256(doc.page_content.encode()).hexdigest()[:24]
    )


def get_vector_store(namespace: str) -> PineconeVectorStore:
    """Return a cached LangChain ``PineconeVectorStore`` for ``namespace``."""
    if not settings.has_pinecone_config():
        raise ValueError(
            "Pinecone Cloud is not configured. "
            "Set PINECONE_API_KEY in your .env file."
        )

    index_name = settings.pinecone_index_name
    cache_key = (index_name, namespace)

    with _STORE_CACHE_LOCK:
        cached = _STORE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        embeddings = get_embeddings()
        logger.debug(
            "Initializing cached PineconeVectorStore for index='%s', namespace='%s'",
            index_name,
            namespace,
        )
        store = PineconeVectorStore(
            index_name=index_name,
            embedding=embeddings,
            namespace=namespace,
            pinecone_api_key=settings.pinecone_api_key,
        )
        _STORE_CACHE[cache_key] = store
        return store


def clear_vector_store_cache() -> None:
    """Clear cached ``PineconeVectorStore`` handles (useful for tests)."""
    with _STORE_CACHE_LOCK:
        _STORE_CACHE.clear()


def ingest_documents(
    documents: list[Document],
    namespace: str,
    *,
    batch_size: int = _UPSERT_BATCH_SIZE,
    source_id: str | None = None,
    version: str = "v1",
    ids: list[str] | None = None,
    mirror_fts: bool | None = None,
) -> int:
    """Idempotently embed documents and upsert them into Pinecone."""
    if not documents:
        logger.warning("ingest_documents called with empty list — skipping.")
        return 0

    if ids is not None and len(ids) != len(documents):
        raise ValueError("Length of 'ids' must match length of 'documents'.")

    resolved_ids = ids or [
        make_chunk_id(
            source_id or _derive_source_id(doc),
            str(doc.metadata.get("version") or version),
            int(doc.metadata.get("chunk_index", idx)),
        )
        for idx, doc in enumerate(documents)
    ]

    store = get_vector_store(namespace)
    logger.info(
        "Ingesting %d document(s) into Pinecone namespace '%s' (batch_size=%d)…",
        len(documents),
        namespace,
        batch_size,
    )

    total_ingested = 0
    try:
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            batch_ids = resolved_ids[start : start + batch_size]
            for doc, cid in zip(batch, batch_ids, strict=True):
                doc.metadata.setdefault("chunk_id", cid)
            store.add_documents(batch, ids=batch_ids)
            total_ingested += len(batch)
    except Exception as exc:
        logger.error("Ingestion failed after %d/%d documents: %s", total_ingested, len(documents), exc)
        raise RuntimeError(f"Document ingestion failed: {exc}") from exc

    should_mirror = settings.fts_enabled if mirror_fts is None else mirror_fts
    if should_mirror:
        try:
            from finsight.db import register_document_chunks_sync

            mirrored = register_document_chunks_sync(
                namespace=namespace,
                documents=documents,
                version=version,
            )
            logger.info("Mirrored %d chunk(s) into Postgres FTS for namespace '%s'.", mirrored, namespace)
        except Exception:
            logger.warning(
                "Could not mirror chunks to Postgres FTS for namespace '%s'; Pinecone upsert succeeded.",
                namespace,
                exc_info=True,
            )

    query_cache.bump_scope_revision(namespace)
    logger.info("Ingested %d document(s) into Pinecone namespace '%s'.", total_ingested, namespace)
    return total_ingested


def delete_vectors(ids: list[str], namespace: str) -> int:
    """Delete specific vector IDs from a Pinecone namespace."""
    if not ids:
        return 0
    store = get_vector_store(namespace)
    store.delete(ids=ids, namespace=namespace)
    query_cache.bump_scope_revision(namespace)
    return len(ids)


def similarity_search(
    query: str,
    namespace: str,
    *,
    k: int = 0,
    filter_metadata: dict[str, Any] | None = None,
) -> list[Document]:
    """Search for documents similar to ``query`` inside ``namespace``."""
    k = k or settings.retrieval_top_k
    store = get_vector_store(namespace)

    logger.info(
        "Similarity search (Pinecone %s): query=%.80s…, k=%d, filter=%s",
        namespace,
        query,
        k,
        filter_metadata,
    )

    try:
        results = store.similarity_search_with_score(query, k=k, filter=filter_metadata)
        documents: list[Document] = []
        for doc, score in results:
            doc.metadata["score"] = score
            documents.append(doc)
        return documents
    except Exception as exc:
        logger.error("Similarity search failed: %s", exc)
        raise RuntimeError(f"Search failed: {exc}") from exc

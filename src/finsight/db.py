"""PostgreSQL persistence for sessions, jobs, document registry, FTS chunks, and XBRL facts."""

from __future__ import annotations

import json
import logging
from typing import Any

import asyncpg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from finsight.config import settings

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    thread_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    session_name TEXT NOT NULL DEFAULT 'New Session',
    message_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sessions_tenant_updated
    ON sessions (tenant_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS session_messages (
    id BIGSERIAL PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES sessions(thread_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    citations_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    route TEXT,
    execution_time_ms DOUBLE PRECISION,
    cached_at TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_session_messages_thread
    ON session_messages (tenant_id, thread_id, id ASC);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    filename TEXT,
    status TEXT NOT NULL,
    chunks_ingested INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant_created
    ON ingestion_jobs (tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    source_id TEXT NOT NULL,
    title TEXT,
    ticker TEXT,
    cik TEXT,
    form_type TEXT,
    fiscal_year TEXT,
    fiscal_period TEXT,
    version TEXT NOT NULL DEFAULT 'v1',
    trust_tier TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (namespace, source_id, version)
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    namespace TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    search_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX IF NOT EXISTS idx_document_chunks_namespace
    ON document_chunks (namespace);
CREATE INDEX IF NOT EXISTS idx_document_chunks_search_tsv
    ON document_chunks USING GIN (search_tsv);

CREATE TABLE IF NOT EXISTS financial_facts (
    fact_id TEXT PRIMARY KEY,
    cik TEXT NOT NULL,
    ticker TEXT NOT NULL,
    company_name TEXT,
    metric_name TEXT NOT NULL,
    taxonomy TEXT NOT NULL DEFAULT 'us-gaap',
    tag TEXT NOT NULL,
    unit TEXT NOT NULL,
    fiscal_year TEXT NOT NULL,
    fiscal_period TEXT NOT NULL,
    period_start TEXT,
    period_end TEXT NOT NULL,
    filed_at TEXT NOT NULL,
    form_type TEXT NOT NULL,
    accession_number TEXT,
    value DOUBLE PRECISION NOT NULL,
    is_restated BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_financial_facts_lookup
    ON financial_facts (ticker, metric_name, period_end DESC);
"""


class Database:
    """Async PostgreSQL repository wrapping an ``asyncpg.Pool``."""

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or settings.database_url
        self.pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        if self.pool is not None:
            return
        self.pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=10)
        async with self.pool.acquire() as conn:
            await conn.execute(_SCHEMA_SQL)
        logger.info("PostgreSQL pool connected and schema ensured.")

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
            logger.info("PostgreSQL pool closed.")

    async def ping(self) -> bool:
        if self.pool is None:
            return False
        async with self.pool.acquire() as conn:
            val = await conn.fetchval("SELECT 1")
            return val == 1

    def _require_pool(self) -> asyncpg.Pool:
        if self.pool is None:
            raise RuntimeError("Database pool is not connected.")
        return self.pool

    # ── Sessions (strictly tenant-scoped) ────────────────────────────
    async def upsert_session(
        self,
        *,
        thread_id: str,
        tenant_id: str,
        user_id: str,
        namespace: str,
        session_name: str | None = None,
        message_count: int = 0,
    ) -> None:
        pool = self._require_pool()
        title = (session_name or "New Session").strip() or "New Session"
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO sessions (thread_id, tenant_id, user_id, namespace, session_name, message_count)
                VALUES ($1, $2, $3, $4, $5, $6)
                ON CONFLICT (thread_id) DO UPDATE SET
                    session_name = CASE
                        WHEN sessions.session_name = 'New Session' AND EXCLUDED.session_name <> 'New Session'
                        THEN EXCLUDED.session_name
                        ELSE sessions.session_name
                    END,
                    message_count = GREATEST(sessions.message_count, EXCLUDED.message_count),
                    updated_at = NOW()
                WHERE sessions.tenant_id = EXCLUDED.tenant_id
                """,
                thread_id,
                tenant_id,
                user_id,
                namespace,
                title,
                message_count,
            )

    async def list_sessions(self, *, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT thread_id, session_name, message_count, updated_at
                FROM sessions
                WHERE tenant_id = $1
                ORDER BY updated_at DESC
                LIMIT $2
                """,
                tenant_id,
                limit,
            )
        return [
            {
                "thread_id": row["thread_id"],
                "session_name": row["session_name"],
                "message_count": row["message_count"],
                "last_updated": row["updated_at"].isoformat(),
            }
            for row in rows
        ]

    async def get_session(self, *, thread_id: str, tenant_id: str) -> dict[str, Any] | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT thread_id, tenant_id, user_id, namespace, session_name, message_count, updated_at
                FROM sessions
                WHERE thread_id = $1 AND tenant_id = $2
                """,
                thread_id,
                tenant_id,
            )
        return dict(row) if row is not None else None

    async def rename_session(self, *, thread_id: str, tenant_id: str, session_name: str) -> bool:
        pool = self._require_pool()
        clean_name = session_name.strip()[:120] or "New Session"
        async with pool.acquire() as conn:
            result = await conn.execute(
                """
                UPDATE sessions
                SET session_name = $3, updated_at = NOW()
                WHERE thread_id = $1 AND tenant_id = $2
                """,
                thread_id,
                tenant_id,
                clean_name,
            )
        return result.endswith("1")

    async def delete_session(self, *, thread_id: str, tenant_id: str) -> bool:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM sessions WHERE thread_id = $1 AND tenant_id = $2",
                thread_id,
                tenant_id,
            )
        return result.endswith("1")

    async def append_message(
        self,
        *,
        thread_id: str,
        tenant_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
        route: str | None = None,
        execution_time_ms: float | None = None,
        cached_at: str | None = None,
    ) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO session_messages (
                    thread_id, tenant_id, role, content, sources_json, citations_json,
                    route, execution_time_ms, cached_at
                ) VALUES ($1,$2,$3,$4,$5::jsonb,$6::jsonb,$7,$8,$9)
                """,
                thread_id,
                tenant_id,
                role,
                content,
                json.dumps(sources or [], default=str),
                json.dumps(citations or [], default=str),
                route,
                execution_time_ms,
                cached_at,
            )

    async def get_session_messages(self, *, thread_id: str, tenant_id: str) -> list[dict[str, Any]]:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT role, content, sources_json, citations_json, route, execution_time_ms, cached_at, created_at
                FROM session_messages
                WHERE thread_id = $1 AND tenant_id = $2
                ORDER BY id ASC
                """,
                thread_id,
                tenant_id,
            )
        out: list[dict[str, Any]] = []
        for row in rows:
            sources = row["sources_json"]
            citations = row["citations_json"]
            out.append({
                "role": row["role"],
                "content": row["content"],
                "sources": json.loads(sources) if isinstance(sources, str) else list(sources or []),
                "citations": json.loads(citations) if isinstance(citations, str) else list(citations or []),
                "route": row["route"],
                "execution_time_ms": row["execution_time_ms"],
                "cached_at": row["cached_at"],
                "created_at": row["created_at"].isoformat(),
            })
        return out

    # ── Ingestion Jobs (strictly tenant-scoped) ──────────────────────
    async def create_job(
        self,
        *,
        job_id: str,
        tenant_id: str,
        thread_id: str,
        namespace: str,
        filename: str,
        status: str = "queued",
    ) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO ingestion_jobs (job_id, tenant_id, thread_id, namespace, filename, status)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                job_id,
                tenant_id,
                thread_id,
                namespace,
                filename,
                status,
            )

    async def update_job(
        self,
        *,
        job_id: str,
        status: str,
        chunks_ingested: int | None = None,
        error: str | None = None,
    ) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = $2,
                    chunks_ingested = COALESCE($3, chunks_ingested),
                    error = $4,
                    updated_at = NOW()
                WHERE job_id = $1
                """,
                job_id,
                status,
                chunks_ingested,
                error,
            )

    async def get_job(self, *, job_id: str, tenant_id: str) -> dict[str, Any] | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT job_id, thread_id, filename, status, chunks_ingested, error, created_at, updated_at
                FROM ingestion_jobs
                WHERE job_id = $1 AND tenant_id = $2
                """,
                job_id,
                tenant_id,
            )
        if row is None:
            return None
        return {
            "job_id": row["job_id"],
            "thread_id": row["thread_id"],
            "filename": row["filename"],
            "status": row["status"],
            "chunks_ingested": row["chunks_ingested"],
            "error": row["error"],
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }

    async def list_jobs(
        self,
        *,
        tenant_id: str,
        thread_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            if thread_id:
                rows = await conn.fetch(
                    """
                    SELECT job_id, thread_id, filename, status, chunks_ingested, error, created_at, updated_at
                    FROM ingestion_jobs
                    WHERE tenant_id = $1 AND thread_id = $2
                    ORDER BY created_at DESC
                    LIMIT $3
                    """,
                    tenant_id,
                    thread_id,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT job_id, thread_id, filename, status, chunks_ingested, error, created_at, updated_at
                    FROM ingestion_jobs
                    WHERE tenant_id = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    tenant_id,
                    limit,
                )
        return [
            {
                "job_id": row["job_id"],
                "thread_id": row["thread_id"],
                "filename": row["filename"],
                "status": row["status"],
                "chunks_ingested": row["chunks_ingested"],
                "error": row["error"],
                "created_at": row["created_at"].isoformat(),
                "updated_at": row["updated_at"].isoformat(),
            }
            for row in rows
        ]

    # ── Document Registry & FTS Hybrid Chunks ────────────────────────
    async def register_document_chunks(
        self,
        *,
        doc_id: str,
        namespace: str,
        source_id: str,
        chunks: list[dict[str, Any]],
        title: str | None = None,
        ticker: str | None = None,
        cik: str | None = None,
        form_type: str | None = None,
        fiscal_year: str | None = None,
        fiscal_period: str | None = None,
        version: str = "v1",
        trust_tier: str | None = None,
    ) -> int:
        """Idempotently replace a document's chunks in Postgres FTS registry."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, namespace, source_id, title, ticker, cik,
                        form_type, fiscal_year, fiscal_period, version, trust_tier, chunk_count
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        ticker = EXCLUDED.ticker,
                        cik = EXCLUDED.cik,
                        form_type = EXCLUDED.form_type,
                        fiscal_year = EXCLUDED.fiscal_year,
                        fiscal_period = EXCLUDED.fiscal_period,
                        trust_tier = EXCLUDED.trust_tier,
                        chunk_count = EXCLUDED.chunk_count,
                        created_at = NOW()
                    """,
                    doc_id,
                    namespace,
                    source_id,
                    title,
                    ticker,
                    cik,
                    form_type,
                    fiscal_year,
                    fiscal_period,
                    version,
                    trust_tier,
                    len(chunks),
                )
                await conn.execute("DELETE FROM document_chunks WHERE doc_id = $1", doc_id)
                if chunks:
                    await conn.executemany(
                        """
                        INSERT INTO document_chunks (chunk_id, doc_id, namespace, chunk_index, content, metadata_json)
                        VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                        """,
                        [
                            (
                                c["chunk_id"],
                                doc_id,
                                namespace,
                                int(c["chunk_index"]),
                                c["content"],
                                json.dumps(c.get("metadata", {})),
                            )
                            for c in chunks
                        ],
                    )
        return len(chunks)

    async def delete_document_by_source(self, *, namespace: str, source_id: str) -> list[str]:
        """Delete a document and its chunks, returning deleted vector/chunk IDs."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT dc.chunk_id
                FROM document_chunks dc
                JOIN documents d ON d.doc_id = dc.doc_id
                WHERE d.namespace = $1 AND d.source_id = $2
                """,
                namespace,
                source_id,
            )
            await conn.execute(
                "DELETE FROM documents WHERE namespace = $1 AND source_id = $2",
                namespace,
                source_id,
            )
        return [r["chunk_id"] for r in rows]

    async def search_chunks_fts(
        self,
        *,
        query: str,
        namespaces: list[str],
        top_k: int = 20,
        ticker: str | None = None,
        fiscal_year: str | None = None,
        doc_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run Postgres ``tsvector`` lexical ranking across allowed namespaces."""
        if not query.strip() or not namespaces:
            return []
        import re as _re

        pool = self._require_pool()
        filters_sql: list[str] = ["namespace = ANY($2::text[])"]
        filter_params: list[Any] = [namespaces]
        idx = 3

        if ticker:
            filters_sql.append(
                f"(metadata_json->>'ticker' = ${idx} OR metadata_json->>'ticker' IS NULL)"
            )
            filter_params.append(ticker.upper())
            idx += 1
        if fiscal_year:
            filters_sql.append(
                f"(metadata_json->>'fiscal_year' = ${idx} OR metadata_json->>'fiscal_year' IS NULL)"
            )
            filter_params.append(str(fiscal_year))
            idx += 1
        if doc_type:
            filters_sql.append(f"metadata_json->>'type' = ${idx}")
            filter_params.append(doc_type)
            idx += 1

        filter_params.append(top_k)

        async def _run(tsquery_expr: str, query_param: str):
            sql = f"""
                SELECT chunk_id, content, metadata_json,
                       ts_rank_cd(search_tsv, {tsquery_expr}) AS rank
                FROM document_chunks
                WHERE search_tsv @@ {tsquery_expr} AND {' AND '.join(filters_sql)}
                ORDER BY rank DESC
                LIMIT ${idx}
            """
            async with pool.acquire() as conn:
                return await conn.fetch(sql, query_param, *filter_params)

        # First try strict AND/websearch matching for exact multi-term precision.
        rows = await _run("websearch_to_tsquery('english', $1)", query)
        if not rows:
            # Fall back to safe OR matching across alphanumeric terms so natural
            # queries like "Apple Services gross margin" still hit relevant chunks.
            tokens = [t for t in _re.findall(r"[a-zA-Z0-9]+", query) if len(t) >= 2]
            if tokens:
                or_query = " | ".join(dict.fromkeys(tokens))
                rows = await _run("to_tsquery('english', $1)", or_query)
        results: list[dict[str, Any]] = []
        for row in rows:
            meta = row["metadata_json"]
            if isinstance(meta, str):
                meta = json.loads(meta)
            else:
                meta = dict(meta)
            meta["chunk_id"] = row["chunk_id"]
            meta["fts_score"] = float(row["rank"])
            results.append({"content": row["content"], "metadata": meta})
        return results

    # ── Structured XBRL Financial Facts ──────────────────────────────
    async def upsert_financial_facts(self, facts: list[dict[str, Any]]) -> int:
        """Upsert normalized SEC EDGAR XBRL facts idempotently."""
        if not facts:
            return 0
        pool = self._require_pool()
        rows = []
        for fact in facts:
            fact_id = (
                f"{fact['cik']}:{fact['metric_name']}:{fact['fiscal_year']}:"
                f"{fact['fiscal_period']}:{fact['period_end']}"
            )
            rows.append((
                fact_id,
                fact["cik"],
                fact["ticker"],
                fact.get("company_name"),
                fact["metric_name"],
                fact.get("taxonomy", "us-gaap"),
                fact["tag"],
                fact["unit"],
                str(fact["fiscal_year"]),
                fact["fiscal_period"],
                fact.get("period_start"),
                fact["period_end"],
                fact["filed_at"],
                fact["form_type"],
                fact.get("accession_number"),
                float(fact["value"]),
                bool(fact.get("is_restated", False)),
            ))

        async with pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO financial_facts (
                    fact_id, cik, ticker, company_name, metric_name, taxonomy, tag,
                    unit, fiscal_year, fiscal_period, period_start, period_end,
                    filed_at, form_type, accession_number, value, is_restated
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17)
                ON CONFLICT (fact_id) DO UPDATE SET
                    tag = EXCLUDED.tag,
                    unit = EXCLUDED.unit,
                    filed_at = EXCLUDED.filed_at,
                    form_type = EXCLUDED.form_type,
                    accession_number = EXCLUDED.accession_number,
                    value = EXCLUDED.value,
                    is_restated = EXCLUDED.is_restated,
                    updated_at = NOW()
                WHERE EXCLUDED.filed_at >= financial_facts.filed_at
                """,
                rows,
            )
        return len(rows)

    async def query_financial_facts(
        self,
        *,
        ticker: str,
        metric_name: str | None = None,
        fiscal_year: str | None = None,
        fiscal_period: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query structured SEC XBRL financial facts for exact figures."""
        pool = self._require_pool()
        conditions = ["ticker = $1"]
        params: list[Any] = [ticker.upper()]
        idx = 2

        if metric_name:
            conditions.append(f"metric_name = ${idx}")
            params.append(metric_name)
            idx += 1
        if fiscal_year:
            conditions.append(f"fiscal_year = ${idx}")
            params.append(str(fiscal_year))
            idx += 1
        if fiscal_period:
            conditions.append(f"fiscal_period = ${idx}")
            params.append(fiscal_period.upper())
            idx += 1

        params.append(limit)
        sql = f"""
            SELECT cik, ticker, company_name, metric_name, tag, unit, fiscal_year,
                   fiscal_period, period_start, period_end, filed_at, form_type,
                   accession_number, value, is_restated
            FROM financial_facts
            WHERE {' AND '.join(conditions)}
            ORDER BY period_end DESC, filed_at DESC
            LIMIT ${idx}
        """
        async with pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)
        return [dict(r) for r in rows]


async def open_postgres_checkpointer(dsn: str | None = None):
    """Return an async context manager yielding a ready ``AsyncPostgresSaver``."""
    return AsyncPostgresSaver.from_conn_string(dsn or settings.database_url)


# ======================================================================
# Synchronous Postgres FTS Helpers (used by HybridRetriever & ingestion)
# ======================================================================

def _extract_fts_filters(filter_dict: dict[str, Any] | None) -> tuple[str | None, str | None, str | None]:
    """Extract scalar ``(ticker, fiscal_year, doc_type)`` filters from Pinecone-style dicts."""
    if not filter_dict:
        return None, None, None

    ticker: str | None = None
    fiscal_year: str | None = None
    doc_type: str | None = None

    def _walk(node: dict[str, Any]) -> None:
        nonlocal ticker, fiscal_year, doc_type
        for key, val in node.items():
            if key == "$and" and isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        _walk(item)
            elif key == "ticker" and isinstance(val, str) and not ticker:
                ticker = val.upper()
            elif key == "fiscal_year" and val is not None and not isinstance(val, dict) and not fiscal_year:
                fiscal_year = str(val)
            elif key == "type" and isinstance(val, str) and not doc_type:
                doc_type = val

    _walk(filter_dict)
    return ticker, fiscal_year, doc_type


def search_chunks_fts_sync(
    *,
    query: str,
    namespaces: list[str],
    top_k: int = 20,
    filter_dict: dict[str, Any] | None = None,
    dsn: str | None = None,
) -> list[Any]:
    """Synchronous ``psycopg`` wrapper for PostgreSQL ``tsvector`` lexical search."""
    if not query.strip() or not namespaces:
        return []

    import re as _re

    import psycopg
    from langchain_core.documents import Document

    ticker, fiscal_year, doc_type = _extract_fts_filters(filter_dict)
    filters_sql: list[str] = ["namespace = ANY(%s::text[])"]
    filter_params: list[Any] = [namespaces]
    if ticker:
        filters_sql.append("(metadata_json->>'ticker' = %s OR metadata_json->>'ticker' IS NULL)")
        filter_params.append(ticker)
    if fiscal_year:
        filters_sql.append("(metadata_json->>'fiscal_year' = %s OR metadata_json->>'fiscal_year' IS NULL)")
        filter_params.append(fiscal_year)
    if doc_type:
        filters_sql.append("metadata_json->>'type' = %s")
        filter_params.append(doc_type)

    target_dsn = dsn or settings.database_url
    where_clause = " AND ".join(filters_sql)

    with psycopg.connect(target_dsn, connect_timeout=2) as conn:
        with conn.cursor() as cur:
            def _run(tsquery_expr: str, query_param: str):
                sql = f"""
                    SELECT chunk_id, content, metadata_json,
                           ts_rank_cd(search_tsv, {tsquery_expr}) AS rank
                    FROM document_chunks
                    WHERE search_tsv @@ {tsquery_expr} AND {where_clause}
                    ORDER BY rank DESC
                    LIMIT %s
                """
                cur.execute(sql, (query_param, *filter_params, top_k))
                return cur.fetchall()

            rows = _run("websearch_to_tsquery('english', %s)", query)
            if not rows:
                tokens = [t for t in _re.findall(r"[a-zA-Z0-9]+", query) if len(t) >= 2]
                if tokens:
                    or_query = " | ".join(dict.fromkeys(tokens))
                    rows = _run("to_tsquery('english', %s)", or_query)

    docs: list[Document] = []
    for chunk_id, content, metadata_json, rank in rows:
        meta = json.loads(metadata_json) if isinstance(metadata_json, str) else dict(metadata_json or {})
        meta["chunk_id"] = chunk_id
        meta["fts_score"] = float(rank)
        docs.append(Document(page_content=content, metadata=meta))
    return docs


def make_sync_fts_search(dsn: str | None = None):
    """Return a ``HybridRetriever``-compatible sync FTS callback."""
    target_dsn = dsn or settings.database_url

    def _fts_fn(
        *,
        query: str,
        namespaces: list[str],
        top_k: int = 20,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[Any]:
        return search_chunks_fts_sync(
            query=query,
            namespaces=namespaces,
            top_k=top_k,
            filter_dict=filter_dict,
            dsn=target_dsn,
        )

    return _fts_fn


def register_document_chunks_sync(
    *,
    namespace: str,
    documents: list[Any],
    version: str = "v1",
    dsn: str | None = None,
) -> int:
    """Best-effort sync mirror of ingested LangChain ``Document`` chunks into Postgres FTS."""
    if not documents:
        return 0

    import hashlib

    import psycopg

    target_dsn = dsn or settings.database_url
    grouped: dict[str, list[Any]] = {}
    for doc in documents:
        meta = doc.metadata or {}
        src = str(
            meta.get("source_id")
            or meta.get("accession_number")
            or meta.get("source")
            or meta.get("source_file")
            or "unknown"
        )
        grouped.setdefault(src, []).append(doc)

    total = 0
    with psycopg.connect(target_dsn, connect_timeout=2) as conn:
        with conn.cursor() as cur:
            for source_id, docs in grouped.items():
                first_meta = docs[0].metadata or {}
                doc_id = hashlib.sha256(f"{namespace}:{source_id}:{version}".encode()).hexdigest()[:32]
                cur.execute(
                    """
                    INSERT INTO documents (
                        doc_id, namespace, source_id, title, ticker, cik,
                        form_type, fiscal_year, fiscal_period, version, trust_tier, chunk_count
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        ticker = EXCLUDED.ticker,
                        cik = EXCLUDED.cik,
                        form_type = EXCLUDED.form_type,
                        fiscal_year = EXCLUDED.fiscal_year,
                        fiscal_period = EXCLUDED.fiscal_period,
                        trust_tier = EXCLUDED.trust_tier,
                        chunk_count = EXCLUDED.chunk_count,
                        created_at = NOW()
                    """,
                    (
                        doc_id,
                        namespace,
                        source_id,
                        first_meta.get("title"),
                        first_meta.get("ticker"),
                        first_meta.get("cik"),
                        first_meta.get("filing_type") or first_meta.get("form_type"),
                        str(first_meta["fiscal_year"]) if first_meta.get("fiscal_year") is not None else None,
                        first_meta.get("fiscal_period"),
                        str(first_meta.get("version") or version),
                        first_meta.get("trust_tier"),
                        len(docs),
                    ),
                )
                cur.execute("DELETE FROM document_chunks WHERE doc_id = %s", (doc_id,))
                rows = [
                    (
                        str(d.metadata.get("chunk_id") or hashlib.sha256(f"{doc_id}:{i}".encode()).hexdigest()[:48]),
                        doc_id,
                        namespace,
                        int(d.metadata.get("chunk_index", i)),
                        d.page_content,
                        json.dumps(d.metadata or {}),
                    )
                    for i, d in enumerate(docs)
                ]
                cur.executemany(
                    """
                    INSERT INTO document_chunks (chunk_id, doc_id, namespace, chunk_index, content, metadata_json)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        metadata_json = EXCLUDED.metadata_json
                    """,
                    rows,
                )
                total += len(rows)
        conn.commit()
    return total

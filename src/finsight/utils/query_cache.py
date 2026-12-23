"""Session-scoped query cache with intent-based TTLs (Redis default, SQLite fallback)."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finsight.config import settings

logger = logging.getLogger(__name__)

_TTL_LIVE_SECONDS = 15 * 60            # 15 min for live/market quotes
_TTL_WEB_SECONDS = 24 * 60 * 60        # 24 h for web-researched answers
_TTL_FILING_SECONDS = 30 * 24 * 60 * 60  # 30 d for historical filings (revision-invalidated)
_MAX_CACHE_ENTRIES = 1000


def ttl_for_route(route: str | None = None, *, is_live_query: bool = False) -> int:
    """Return intent-appropriate cache TTL in seconds."""
    if is_live_query or route == "market_data":
        return _TTL_LIVE_SECONDS
    if route == "explicit_web_search":
        return _TTL_WEB_SECONDS
    return _TTL_FILING_SECONDS


def _normalized_query(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def _build_cache_key(
    query: str,
    scope_id: str,
    revision: int,
    prompt_fingerprint: str,
    model_fingerprint: str,
) -> str:
    payload = json.dumps(
        [scope_id, revision, _normalized_query(query), prompt_fingerprint, model_fingerprint],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RedisQueryCache:
    """Distributed revision-aware query cache backed by Redis."""

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        client: Any | None = None,
        ttl_seconds: int = _TTL_FILING_SECONDS,
        key_prefix: str = "finsight:qcache",
    ) -> None:
        self._redis_url = redis_url or settings.redis_url
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._prefix = key_prefix

    def _get_client(self) -> Any:
        if self._client is None:
            import redis

            self._client = redis.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._client

    def _rev_key(self, scope_id: str) -> str:
        return f"{self._prefix}:rev:{scope_id}"

    def _entry_key(self, cache_key: str) -> str:
        return f"{self._prefix}:entry:{cache_key}"

    def lookup(
        self,
        query: str,
        *,
        scope_id: str | None,
        prompt_fingerprint: str,
        model_fingerprint: str,
        bypass: bool = False,
    ) -> tuple[int | None, dict[str, Any] | None]:
        if not scope_id or not query.strip():
            return None, None
        try:
            client = self._get_client()
            raw_rev = client.get(self._rev_key(scope_id))
            revision = int(raw_rev) if raw_rev is not None else 0
            if bypass:
                return revision, None

            key = _build_cache_key(query, scope_id, revision, prompt_fingerprint, model_fingerprint)
            raw_entry = client.get(self._entry_key(key))
            if not raw_entry:
                return revision, None

            parsed = json.loads(raw_entry)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("documents"), list):
                client.delete(self._entry_key(key))
                return revision, None

            logger.info("Redis query cache hit for scope %s", scope_id)
            return revision, {
                "answer": parsed["answer"],
                "documents": parsed["documents"],
                "citations": parsed.get("citations", []),
                "route": parsed.get("route", "cached"),
                "created_at": parsed.get("created_at"),
            }
        except Exception:
            logger.warning("Redis query cache lookup failed; continuing without cache.", exc_info=True)
            return None, None

    def get_scope_revision(self, scope_id: str | None) -> int | None:
        if not scope_id:
            return None
        try:
            raw_rev = self._get_client().get(self._rev_key(scope_id))
            return int(raw_rev) if raw_rev is not None else 0
        except Exception:
            logger.warning("Could not read Redis cache revision for scope %s.", scope_id, exc_info=True)
            return None

    def set(
        self,
        query: str,
        answer: str,
        documents: list[dict[str, Any]],
        *,
        scope_id: str | None,
        expected_revision: int | None,
        prompt_fingerprint: str,
        model_fingerprint: str,
        route: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        if not scope_id or expected_revision is None or not answer.strip() or not documents:
            return
        try:
            client = self._get_client()
            rev_key = self._rev_key(scope_id)
            pipe = client.pipeline(transaction=True)
            pipe.watch(rev_key)
            raw_rev = pipe.get(rev_key)
            current_revision = int(raw_rev) if raw_rev is not None else 0
            if current_revision != expected_revision:
                logger.info("Skipping Redis cache write: scope %s changed during generation.", scope_id)
                pipe.unwatch()
                return

            key = _build_cache_key(query, scope_id, current_revision, prompt_fingerprint, model_fingerprint)
            effective_ttl = ttl_seconds if ttl_seconds is not None else (ttl_for_route(route) if route else self._ttl_seconds)
            payload = json.dumps(
                {
                    "answer": answer,
                    "documents": documents,
                    "citations": citations or [],
                    "route": route or "simple",
                    "created_at": datetime.now(UTC).isoformat(),
                },
                ensure_ascii=False,
                default=str,
            )
            pipe.multi()
            pipe.setex(self._entry_key(key), effective_ttl, payload)
            pipe.execute()
        except Exception:
            logger.warning("Redis query cache write failed; continuing without cache.", exc_info=True)

    def bump_scope_revision(self, scope_id: str | None) -> None:
        if not scope_id:
            return
        try:
            self._get_client().incr(self._rev_key(scope_id))
        except Exception:
            logger.warning("Could not advance Redis cache revision for scope %s.", scope_id, exc_info=True)


class QueryCache:
    """SQLite-backed revision-aware query cache (offline fallback & unit tests)."""

    def __init__(self, cache_file: Path | None = None) -> None:
        self.cache_file = cache_file

    def _path(self) -> Path:
        return self.cache_file or (settings.cache_dir / "session_query_cache.sqlite")

    def _connect(self) -> sqlite3.Connection:
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS scope_revisions (
                scope_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS query_entries (
                cache_key TEXT PRIMARY KEY,
                scope_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                route TEXT,
                citations_json TEXT,
                ttl_seconds INTEGER,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_query_entries_created_at
                ON query_entries(created_at);
            """
        )
        return connection

    def lookup(
        self,
        query: str,
        *,
        scope_id: str | None,
        prompt_fingerprint: str,
        model_fingerprint: str,
        bypass: bool = False,
    ) -> tuple[int | None, dict[str, Any] | None]:
        if not scope_id or not query.strip():
            return None, None
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT revision FROM scope_revisions WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            revision = int(row["revision"]) if row else 0
            if bypass:
                return revision, None
            key = _build_cache_key(query, scope_id, revision, prompt_fingerprint, model_fingerprint)
            entry = connection.execute(
                "SELECT answer, sources_json, route, citations_json, ttl_seconds, created_at "
                "FROM query_entries WHERE cache_key = ?",
                (key,),
            ).fetchone()

            if not entry:
                return revision, None
            ttl = int(entry["ttl_seconds"]) if entry["ttl_seconds"] else _TTL_FILING_SECONDS
            created_ts = float(entry["created_at"])
            if time.time() - created_ts > ttl:
                connection.execute("DELETE FROM query_entries WHERE cache_key = ?", (key,))
                connection.commit()
                return revision, None

            try:
                sources = json.loads(entry["sources_json"])
                if not isinstance(sources, list):
                    raise ValueError("Cached sources must be a list")
                citations = json.loads(entry["citations_json"]) if entry["citations_json"] else []
            except (TypeError, ValueError, json.JSONDecodeError):
                connection.execute("DELETE FROM query_entries WHERE cache_key = ?", (key,))
                connection.commit()
                return revision, None

            return revision, {
                "answer": entry["answer"],
                "documents": sources,
                "citations": citations,
                "route": entry["route"] or "cached",
                "created_at": datetime.fromtimestamp(created_ts, tz=UTC).isoformat(),
            }
        except Exception:
            logger.warning("Query cache lookup failed; continuing without cache.", exc_info=True)
            return None, None
        finally:
            if connection is not None:
                connection.close()

    def get_scope_revision(self, scope_id: str | None) -> int | None:
        if not scope_id:
            return None
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT revision FROM scope_revisions WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            return int(row["revision"]) if row else 0
        except Exception:
            logger.warning("Could not read cache revision for scope %s.", scope_id, exc_info=True)
            return None
        finally:
            if connection is not None:
                connection.close()

    def set(
        self,
        query: str,
        answer: str,
        documents: list[dict[str, Any]],
        *,
        scope_id: str | None,
        expected_revision: int | None,
        prompt_fingerprint: str,
        model_fingerprint: str,
        route: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        if not scope_id or expected_revision is None or not answer.strip() or not documents:
            return
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT revision FROM scope_revisions WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            current_revision = int(row["revision"]) if row else 0
            if current_revision != expected_revision:
                connection.rollback()
                return

            key = _build_cache_key(query, scope_id, current_revision, prompt_fingerprint, model_fingerprint)
            effective_ttl = ttl_seconds if ttl_seconds is not None else ttl_for_route(route)
            connection.execute(
                """
                INSERT OR REPLACE INTO query_entries
                    (cache_key, scope_id, revision, answer, sources_json, route, citations_json, ttl_seconds, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    scope_id,
                    current_revision,
                    answer,
                    json.dumps(documents, ensure_ascii=False, default=str),
                    route or "simple",
                    json.dumps(citations or [], ensure_ascii=False, default=str),
                    effective_ttl,
                    time.time(),
                ),
            )
            connection.execute(
                "DELETE FROM query_entries WHERE cache_key IN "
                "(SELECT cache_key FROM query_entries ORDER BY created_at DESC LIMIT -1 OFFSET ?)",
                (_MAX_CACHE_ENTRIES,),
            )
            connection.commit()
        except Exception:
            if connection is not None:
                connection.rollback()
            logger.warning("Query cache write failed; continuing without cache.", exc_info=True)
        finally:
            if connection is not None:
                connection.close()

    def bump_scope_revision(self, scope_id: str | None) -> None:
        if not scope_id:
            return
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            connection.execute(
                """
                INSERT INTO scope_revisions (scope_id, revision) VALUES (?, 1)
                ON CONFLICT(scope_id) DO UPDATE SET revision = revision + 1
                """,
                (scope_id,),
            )
            connection.commit()
        except Exception:
            if connection is not None:
                connection.rollback()
            logger.warning("Could not advance cache revision for scope %s.", scope_id, exc_info=True)
        finally:
            if connection is not None:
                connection.close()


class _QueryCacheProxy:
    """Delegate cache calls to the active Redis or SQLite backend."""

    def __init__(self) -> None:
        self._backend: RedisQueryCache | QueryCache | None = None

    def _resolve(self) -> RedisQueryCache | QueryCache:
        if self._backend is None:
            self._backend = QueryCache() if settings.cache_backend.lower() == "sqlite" else RedisQueryCache()
        return self._backend

    def configure(self, backend: RedisQueryCache | QueryCache) -> None:
        self._backend = backend

    def lookup(self, *args: Any, **kwargs: Any) -> tuple[int | None, dict[str, Any] | None]:
        return self._resolve().lookup(*args, **kwargs)

    def get_scope_revision(self, *args: Any, **kwargs: Any) -> int | None:
        return self._resolve().get_scope_revision(*args, **kwargs)

    def set(self, *args: Any, **kwargs: Any) -> None:
        self._resolve().set(*args, **kwargs)

    def bump_scope_revision(self, *args: Any, **kwargs: Any) -> None:
        self._resolve().bump_scope_revision(*args, **kwargs)


query_cache = _QueryCacheProxy()

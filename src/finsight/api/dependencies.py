"""Shared FastAPI dependencies and runtime lifecycle helpers."""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack
from typing import Any

import redis
from arq import create_pool
from arq.connections import RedisSettings
from fastapi import Request

from finsight.agents.graph import build_rag_agent
from finsight.api.rate_limit import RateLimiter
from finsight.config import settings
from finsight.db import Database, make_sync_fts_search, open_postgres_checkpointer
from finsight.rag.retriever import HybridRetriever
from finsight.utils.llm_provider import get_llm_with_fallback
from finsight.utils.query_cache import RedisQueryCache, query_cache

logger = logging.getLogger(__name__)

# Global cache used by standalone CLI / eval scripts outside FastAPI lifespan.
_agent_graph = None


def build_agent_instance(*, checkpointer: Any | None = None):
    """Construct and compile a FinSight LangGraph agent."""
    primary_llm = get_llm_with_fallback()
    small_llm = get_llm_with_fallback(
        use_small_model=True,
        max_tokens=settings.small_llm_max_tokens,
    )
    fts_search_fn = make_sync_fts_search(settings.database_url) if settings.fts_enabled else None
    retriever = HybridRetriever(documents=[], k=60, fts_search_fn=fts_search_fn)
    return build_rag_agent(retriever, primary_llm, small_llm, checkpointer=checkpointer)


def get_rag_agent():
    """Return the cached synchronous-checkpointer agent for CLI/eval scripts."""
    global _agent_graph
    if _agent_graph is None:
        logger.info("Initializing standalone LangGraph agent...")
        _agent_graph = build_agent_instance()
        logger.info("Standalone LangGraph agent initialized and cached.")
    return _agent_graph


def get_app_agent(request: Request):
    """FastAPI dependency returning the app-scoped async-checkpointed agent."""
    return request.app.state.agent


def get_app_db(request: Request) -> Database:
    """FastAPI dependency returning the shared PostgreSQL ``Database``."""
    return request.app.state.db


def get_app_redis(request: Request) -> Any:
    """FastAPI dependency returning the shared Redis client."""
    return request.app.state.redis_client


def get_app_arq_pool(request: Request) -> Any:
    """FastAPI dependency returning the ARQ Redis job queue pool."""
    return request.app.state.arq_pool


def get_app_rate_limiter(request: Request) -> RateLimiter:
    """FastAPI dependency returning the shared API ``RateLimiter``."""
    return request.app.state.rate_limiter


async def init_app_state(app) -> AsyncExitStack:
    """Initialize Postgres, AsyncPostgresSaver, Redis, ARQ pool, and LangGraph agent."""
    stack = AsyncExitStack()
    try:
        db = Database(settings.database_url)
        await db.connect()
        stack.push_async_callback(db.close)

        checkpointer_cm = await open_postgres_checkpointer(settings.database_url)
        checkpointer = await stack.enter_async_context(checkpointer_cm)
        await checkpointer.setup()

        redis_client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        stack.callback(redis_client.close)

        if settings.cache_backend.lower() == "redis":
            query_cache.configure(RedisQueryCache(client=redis_client))

        arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        stack.push_async_callback(arq_pool.aclose)

        app.state.db = db
        app.state.redis_client = redis_client
        app.state.arq_pool = arq_pool
        app.state.rate_limiter = RateLimiter(redis_client=redis_client)
        app.state.agent = build_agent_instance(checkpointer=checkpointer)
        logger.info("FastAPI runtime initialized (PostgreSQL + Redis + ARQ + LangGraph).")
        return stack
    except Exception:
        await stack.aclose()
        raise

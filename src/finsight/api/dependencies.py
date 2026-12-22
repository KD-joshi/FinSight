"""Shared FastAPI dependencies for initializing and caching the RAG agent."""

from __future__ import annotations

import logging

from finsight.agents.graph import build_rag_agent
from finsight.config import settings
from finsight.rag.retriever import HybridRetriever
from finsight.utils.llm_provider import get_llm_with_fallback

logger = logging.getLogger(__name__)

# Global cache for the compiled LangGraph agent
_agent_graph = None


def get_rag_agent():
    """FastAPI dependency returning the cached compiled LangGraph agent."""
    global _agent_graph

    if _agent_graph is None:
        logger.info("Initializing LangGraph agent for the first time...")

        primary_llm = get_llm_with_fallback()
        small_llm = get_llm_with_fallback(max_tokens=settings.small_llm_max_tokens)

        # BM25 sparse index is disabled for Pinecone Serverless until Phase 3
        # introduces a Pinecone-compatible hybrid retrieval architecture.
        retriever = HybridRetriever(documents=[], k=60)

        _agent_graph = build_rag_agent(retriever, primary_llm, small_llm)
        logger.info("LangGraph agent initialized and cached.")

    return _agent_graph

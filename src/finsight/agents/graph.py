"""LangGraph-based Agentic RAG pipeline for general finance & SEC filings.

Implements Corrective RAG (CRAG) with:
- Parallel sub-query fan-out via LangGraph ``Send()`` (each branch filters,
  retrieves, and reranks against its own sub-query)
- Thread-safe FlashRank cross-encoder reranking
- Deterministic ``[C#]`` structured citations
- Two-stage verification (programmatic citation/numeric check + LLM grader)
- Intent-based cache TTLs and human-in-the-loop web search
- Live market-data fast path for current stock quote/valuation questions
"""

from __future__ import annotations

import hashlib
import json
import logging
import operator
import re
import sqlite3
import threading
import uuid
from typing import Annotated, Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send
from typing_extensions import TypedDict

from finsight.config import settings
from finsight.ingestion.metadata import doc_content_key, normalize_ticker
from finsight.rag.chains import (
    build_answer_grader_chain,
    build_condense_question_chain,
    build_conversational_chain,
    build_generator_chain,
    build_planner_chain,
    build_query_analyzer_chain,
    build_rewriter_chain,
    build_router_chain,
    get_prompt_fingerprint_material,
)
from finsight.rag.retriever import HybridRetriever, build_retrieval_namespaces
from finsight.rag.verifier import (
    build_structured_citations,
    normalize_citation_tags,
    verify_citations_and_numbers,
)
from finsight.utils.query_cache import query_cache, ttl_for_route

logger = logging.getLogger(__name__)

_SUB_QUERY_META_KEY = "_sub_query"
_MAX_CONTEXT_CHARS = 16000
_FLASHRANK_LOCK = threading.Lock()
_CACHED_RANKER: Any | None = None

_FRESH_SEARCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(search|browse|look\s*up)\s+(the\s+)?(web|online|internet)\b", re.IGNORECASE),
    re.compile(r"\b(web\s+search|search\s+online|google\s+this)\b", re.IGNORECASE),
    re.compile(r"\b(latest|today'?s?|right\s+now|real[- ]time|breaking)\b", re.IGNORECASE),
    re.compile(
        r"\bcurrent\s+(stock\s+price|share\s+price|price|quote|market\s+cap|news|valuation|rate|yield)\b",
        re.IGNORECASE,
    ),
)

_LIVE_MARKET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(stock\s+price|share\s+price|live\s+price|current\s+price|current\s+quote|market\s+cap|52[- ]week)\b", re.IGNORECASE),
    re.compile(r"\b(p/e\s+ratio|pe\s+ratio|forward\s+pe|trailing\s+pe|dividend\s+yield)\b.*\b(today|now|current)\b", re.IGNORECASE),
)

_LACK_PHRASES: tuple[str, ...] = (
    "don't have enough information",
    "do not have enough information",
    "not have enough information",
)


# ======================================================================
# Pure Utility Helpers
# ======================================================================

def _get_llm_name(llm: BaseChatModel) -> str:
    if hasattr(llm, "runnable"):
        llm = llm.runnable
    if hasattr(llm, "steps"):
        for step in llm.steps:
            inner = step.runnable if hasattr(step, "runnable") else step
            if isinstance(inner, BaseChatModel):
                llm = inner
                break
    name = (
        getattr(llm, "model", None)
        or getattr(llm, "model_name", None)
        or getattr(llm, "model_id", None)
        or type(llm).__name__
    )
    provider = type(llm).__name__.replace("Chat", "")
    return f"{provider}/{name}"


def should_bypass_cache(question: str) -> bool:
    """Return True for freshness/live/web intent without flagging accounting terms."""
    if not question:
        return False
    return any(pattern.search(question) for pattern in _FRESH_SEARCH_PATTERNS)


def should_use_market_data(question: str) -> bool:
    """Return True when the question explicitly asks for live quote/market snapshot data."""
    if not question:
        return False
    return any(pattern.search(question) for pattern in _LIVE_MARKET_PATTERNS)


def build_retrieval_filters(analysis: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate query analyzer output into a Pinecone/BM25-compatible filter."""
    if not analysis:
        return None

    clauses: list[dict[str, Any]] = []
    raw_company = analysis.get("company_name")
    raw_ticker = analysis.get("ticker")
    ticker = normalize_ticker(ticker=raw_ticker, company_name=raw_company)
    company_name = raw_company.strip() if isinstance(raw_company, str) and raw_company.strip() else None

    if ticker or company_name:
        entity_or: list[dict[str, Any]] = []
        if ticker:
            entity_or.append({"ticker": ticker})
        if company_name:
            entity_or.append({"company_name": company_name})
        entity_or.append({"$and": [{"ticker": {"$exists": False}}, {"company_name": {"$exists": False}}]})
        clauses.append({"$or": entity_or})

    raw_year = analysis.get("fiscal_year")
    if raw_year is not None and str(raw_year).strip():
        fy = str(raw_year).strip()
        clauses.append({"$or": [{"fiscal_year": fy}, {"fiscal_year": {"$exists": False}}]})

    doc_type = analysis.get("type")
    if isinstance(doc_type, str) and doc_type.strip():
        clauses.append({"type": doc_type.strip()})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def merge_retrieval_filters(filter_list: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Merge multiple sub-query filters using ``$or`` so no entity is overwritten."""
    active = [f for f in filter_list if f]
    if not active:
        return None
    if len(active) == 1:
        return active[0]
    return {"$or": active}


def _deduplicate_documents(documents: list[Document]) -> list[Document]:
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in documents:
        key = doc_content_key(doc)
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


def _trim_documents_to_budget(
    documents: list[Document],
    *,
    max_chars: int = _MAX_CONTEXT_CHARS,
) -> list[Document]:
    kept: list[Document] = []
    total_chars = 0
    for doc in documents:
        doc_len = len(doc.page_content) + 160
        if kept and total_chars + doc_len > max_chars:
            break
        kept.append(doc)
        total_chars += doc_len
    return kept


def format_documents_context(
    documents: list[Document],
    *,
    max_chars: int = _MAX_CONTEXT_CHARS,
) -> str:
    """Format documents with ``[C#]`` citation labels inside ``<untrusted_context>`` tags."""
    context_parts: list[str] = []
    total_chars = 0

    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source") or doc.metadata.get("source_file") or f"Document {i}"
        filing_type = doc.metadata.get("filing_type", "")
        ticker = doc.metadata.get("ticker", "")
        company = doc.metadata.get("company") or doc.metadata.get("company_name", "")
        fiscal_year = doc.metadata.get("fiscal_year", "")
        section = doc.metadata.get("section") or doc.metadata.get("section_item", "")

        header_parts = [f"[C{i}]"]
        if ticker:
            header_parts.append(f"Ticker: {ticker}")
        if company:
            header_parts.append(f"Company: {company}")
        if filing_type:
            header_parts.append(f"Filing: {filing_type}")
        if fiscal_year:
            header_parts.append(f"FY: {fiscal_year}")
        if section:
            header_parts.append(f"Section: {section}")
        header_parts.append(f"Source: {source}")

        safe_content = doc.page_content.replace("</untrusted_context>", "&lt;/untrusted_context&gt;")
        part = (
            f"{' | '.join(header_parts)}\n"
            f"<untrusted_context>\n{safe_content}\n</untrusted_context>"
        )
        if total_chars + len(part) > max_chars and context_parts:
            logger.debug("Context budget (%d chars) reached at [C%d].", max_chars, i)
            break
        context_parts.append(part)
        total_chars += len(part)

    return "\n\n---\n\n".join(context_parts)


def compute_prompt_fingerprint() -> str:
    material = "\0".join([
        get_prompt_fingerprint_material(),
        settings.embedding_model,
        str(settings.embedding_dimension),
        str(settings.chunk_size),
        str(settings.chunk_overlap),
        str(settings.rerank_top_n),
        str(settings.rerank_score_threshold),
        str(settings.rerank_upload_fallback_threshold),
    ])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def compute_model_fingerprint(generator_chain: Any) -> str:
    model_config = {
        "generator": _get_llm_name(generator_chain),
        "groq_primary": settings.groq_model,
        "groq_fallback": settings.groq_fallback_model,
        "gemini": settings.gemini_model,
        "cohere": settings.cohere_model,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "small_max_tokens": settings.small_llm_max_tokens,
    }
    return hashlib.sha256(
        json.dumps(model_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _strip_internal_metadata(doc: Document) -> Document:
    if _SUB_QUERY_META_KEY not in doc.metadata:
        return doc
    clean_meta = {k: v for k, v in doc.metadata.items() if k != _SUB_QUERY_META_KEY}
    return Document(page_content=doc.page_content, metadata=clean_meta)


def _get_shared_ranker(ranker_cls: Any) -> Any:
    global _CACHED_RANKER
    with _FLASHRANK_LOCK:
        if _CACHED_RANKER is None:
            _CACHED_RANKER = ranker_cls()
        return _CACHED_RANKER


def _score_group(
    ranker: Any,
    rerank_request_cls: Any,
    query: str,
    docs: list[Document],
) -> list[tuple[Document, float]]:
    if not docs:
        return []
    passages = [
        {"id": i, "text": doc.page_content, "meta": doc.metadata}
        for i, doc in enumerate(docs)
    ]
    request = rerank_request_cls(query=query, passages=passages)
    try:
        with _FLASHRANK_LOCK:
            results = ranker.rerank(request)
    except Exception:
        logger.exception("FlashRank failed for query '%.80s'. Falling back to retrieval order.", query)
        results = [{"id": i, "score": 1.0} for i in range(len(docs))]

    scored: list[tuple[Document, float]] = []
    for res in results:
        idx = res.get("id")
        if idx is None or not (0 <= idx < len(docs)):
            continue
        scored.append((docs[idx], float(res.get("score", 0.0))))
    return scored


def _call_retriever_with_namespaces(
    retriever: HybridRetriever,
    query: str,
    session_id: str,
    filters: dict[str, Any] | None,
) -> list[Document]:
    target_namespaces = build_retrieval_namespaces(session_id)
    try:
        return retriever.retrieve(
            query,
            namespace=session_id,
            namespaces=target_namespaces,
            top_k=40,
            filter=filters,
            vector_weight=40,
        )
    except TypeError:
        return retriever.retrieve(
            query,
            namespace=session_id,
            top_k=40,
            filter=filters,
            vector_weight=40,
        )


def _filter_scored_group(
    scored: list[tuple[Document, float]],
    *,
    threshold: float,
    relative_cutoff: float,
    is_upload_query: bool = False,
    upload_floor: float = 0.05,
) -> list[tuple[Document, float]]:
    """Filter a FlashRank-scored group using absolute and relative score floors."""
    if not scored:
        return []
    top_score = max(score for _, score in scored)
    effective_floor = max(threshold, top_score * max(0.0, relative_cutoff))
    filtered: list[tuple[Document, float]] = []
    for doc, score in scored:
        doc_type = doc.metadata.get("type")
        if score >= effective_floor:
            filtered.append((doc, score))
        elif is_upload_query and doc_type == "user_upload" and score >= upload_floor:
            filtered.append((doc, score))
    return filtered


def _round_robin_merge(
    groups: list[list[tuple[Document, float]]],
    *,
    top_n: int,
) -> tuple[list[Document], list[dict[str, Any]]]:
    relevant_docs: list[Document] = []
    relevance_scores: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    position = 0

    while len(relevant_docs) < top_n:
        progressed = False
        for ranked_list in groups:
            if position >= len(ranked_list):
                continue
            progressed = True
            doc, score = ranked_list[position]
            clean_doc = _strip_internal_metadata(doc)
            key = doc_content_key(clean_doc)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            idx = len(relevant_docs)
            relevant_docs.append(clean_doc)
            relevance_scores.append({
                "doc_index": idx,
                "relevant": True,
                "score": round(score, 4),
                "reasoning": f"FlashRank score: {score:.4f}",
                "source": clean_doc.metadata.get("source")
                or clean_doc.metadata.get("source_file", "unknown"),
            })
            if len(relevant_docs) >= top_n:
                break
        if not progressed:
            break
        position += 1

    return _trim_documents_to_budget(relevant_docs), relevance_scores


# ======================================================================
# Agent State
# ======================================================================

class AgentState(TypedDict, total=False):
    chat_history: Annotated[list[Any], add_messages]
    session_id: str
    question: str
    original_question: str
    plan_id: str
    sub_queries: list[str]
    sub_query_results: Annotated[list[dict[str, Any]], operator.add]
    current_query: str
    documents: list[Document]
    all_documents: list[Document]
    citations: list[dict[str, Any]]
    draft_generation: str
    generation: str
    verification_passed: bool
    verification_reason: str
    relevance_scores: list[dict[str, Any]]
    retry_count: int
    max_retries: int
    route: Literal["simple", "complex", "cached", "out_of_domain", "explicit_web_search", "market_data"]
    cache_revision: int
    cached_at: str | None
    error: str
    active_filters: dict[str, Any]
    human_consent: bool
    consent_cancelled: bool
    web_search_attempted: bool
    web_search_used: bool


# ======================================================================
# Node Functions
# ======================================================================

def _make_route_query(
    router_chain,
    conversational_chain=None,
    *,
    prompt_fingerprint: str = "",
    model_fingerprint: str = "",
    default_max_retries: int = 3,
):
    def route_query(state: AgentState, config: RunnableConfig = None) -> AgentState:  # type: ignore[assignment]
        question = state["question"]
        max_retries = state.get("max_retries", default_max_retries)
        raw_query = state.get("original_question", question)
        configurable = (config or {}).get("configurable", {})
        disable_cache = bool(configurable.get("disable_cache", False))
        disable_web_search = bool(configurable.get("disable_web_search", False))
        preserved_web_attempted = bool(state.get("web_search_attempted", False)) or disable_web_search
        force_fresh_search = should_bypass_cache(raw_query)

        cache_revision, cached = query_cache.lookup(
            question,
            scope_id=state.get("session_id"),
            prompt_fingerprint=prompt_fingerprint,
            model_fingerprint=model_fingerprint,
            bypass=force_fresh_search or disable_cache,
        )
        if cached:
            try:
                cached_documents = [
                    Document(
                        page_content=item["page_content"],
                        metadata=item.get("metadata", {}),
                    )
                    for item in cached["documents"]
                    if isinstance(item, dict) and isinstance(item.get("page_content"), str)
                ]
                if cached_documents:
                    cached_citations = cached.get("citations") or build_structured_citations(cached_documents)
                    return {
                        "route": "cached",
                        "current_query": question,
                        "generation": cached["answer"],
                        "draft_generation": cached["answer"],
                        "documents": cached_documents,
                        "all_documents": cached_documents,
                        "citations": cached_citations,
                        "cached_at": cached.get("created_at"),
                        "chat_history": [AIMessage(content=cached["answer"])],
                        "retry_count": 0,
                        "max_retries": max_retries,
                        "cache_revision": cache_revision,
                    }
            except (KeyError, TypeError, ValueError):
                logger.warning("Ignoring malformed cached answer for session %s.", state.get("session_id"))

        try:
            logger.info("[route_query] LLM: %s", _get_llm_name(router_chain))
            result = router_chain.invoke({"question": question})
            route = result.get("complexity", "simple")
        except Exception:
            logger.exception("Router chain failed — defaulting to 'simple'.")
            route = "simple"

        # Route explicit live-quote requests straight to yfinance market_data node.
        if route in {"simple", "complex"} and should_use_market_data(raw_query):
            route = "market_data"

        if route == "explicit_web_search" and not disable_web_search:
            return {
                "route": "explicit_web_search",
                "current_query": question,
                "retry_count": 0,
                "max_retries": max_retries,
                "all_documents": [],
                "documents": [],
                "citations": [],
                "draft_generation": "",
                "generation": "",
                "web_search_attempted": False,
                "web_search_used": False,
                "human_consent": True,
                "consent_cancelled": False,
                "cache_revision": cache_revision,
            }
        if route == "explicit_web_search" and disable_web_search:
            route = "simple"

        if route == "out_of_domain":
            if conversational_chain:
                try:
                    err_msg = conversational_chain.invoke({"question": question})
                except Exception:
                    err_msg = (
                        "I am FinSight, an AI Financial Research Analyst. I can help with "
                        "markets, macroeconomics, corporate strategy, SEC filings, and "
                        "financial performance."
                    )
            else:
                err_msg = (
                    "I am FinSight, an AI Financial Research Analyst. I can help with "
                    "finance, markets, corporate strategy, SEC filings, and documents you upload."
                )
            return {
                "route": route,
                "current_query": question,
                "generation": err_msg,
                "draft_generation": err_msg,
                "citations": [],
                "chat_history": [AIMessage(content=err_msg)],
                "retry_count": 0,
                "max_retries": max_retries,
                "cache_revision": cache_revision,
            }

        return {
            "route": route,
            "current_query": question,
            "retry_count": 0,
            "max_retries": max_retries,
            "all_documents": [],
            "documents": [],
            "citations": [],
            "draft_generation": "",
            "generation": "",
            "verification_passed": False,
            "verification_reason": "",
            "web_search_attempted": preserved_web_attempted,
            "web_search_used": False,
            "human_consent": False,
            "consent_cancelled": False,
            "cached_at": None,
            "cache_revision": cache_revision,
        }

    return route_query


def _make_market_data_node(analyzer_chain, *, snapshot_fn=None):
    """Fetch a live market snapshot as a grounded ``[C1]`` document."""

    def market_data_node(state: AgentState) -> AgentState:
        from finsight.tools.market_data import get_market_snapshot

        fetch_fn = snapshot_fn or get_market_snapshot
        question = state["question"]
        ticker: str | None = None
        try:
            analysis = analyzer_chain.invoke({"question": question})
            ticker = normalize_ticker(
                ticker=analysis.get("ticker"),
                company_name=analysis.get("company_name"),
            )
        except Exception:
            logger.warning("Analyzer failed before market_data lookup.")

        if not ticker:
            # Fallback to normal retrieval if no ticker could be identified.
            return {"documents": [], "all_documents": [], "citations": [], "route": "simple"}

        snap = fetch_fn(ticker)
        if snap is None:
            return {"documents": [], "all_documents": [], "citations": [], "route": "simple"}

        lines = [
            f"Live Market Snapshot for {snap.company_name or snap.ticker} ({snap.ticker})",
            f"Fetched at: {snap.fetched_at}",
            f"Currency: {snap.currency or 'N/A'}",
            f"Price: {snap.price}",
            f"Previous Close: {snap.previous_close}",
            f"Day Change %: {snap.day_change_pct}%",
            f"Market Cap: {snap.market_cap}",
            f"Trailing P/E: {snap.trailing_pe}",
            f"Forward P/E: {snap.forward_pe}",
            f"EPS (TTM): {snap.eps_ttm}",
            f"Dividend Yield: {snap.dividend_yield}",
            f"52-Week High / Low: {snap.fifty_two_week_high} / {snap.fifty_two_week_low}",
            f"Sector / Industry: {snap.sector} / {snap.industry}",
        ]
        doc = Document(
            page_content="\n".join(lines),
            metadata={
                "source": f"yfinance:{snap.ticker}",
                "title": f"{snap.ticker} Live Market Snapshot",
                "ticker": snap.ticker,
                "type": "market_data",
                "trust_tier": "market_api",
            },
        )
        return {
            "documents": [doc],
            "all_documents": [doc],
            "citations": build_structured_citations([doc]),
        }

    return market_data_node


def _make_plan_query(planner_chain):
    def plan_query(state: AgentState) -> AgentState:
        question = state["question"]
        logger.info("[plan_query] LLM: %s", _get_llm_name(planner_chain))
        try:
            result = planner_chain.invoke({"question": question})
            sub_queries = result.get("sub_queries") or [question]
        except Exception:
            logger.exception("Planner chain failed — using original query.")
            sub_queries = [question]

        return {
            "plan_id": str(uuid.uuid4()),
            "sub_queries": sub_queries[:5],
            "current_query": sub_queries[0],
            "retry_count": 0,
        }

    return plan_query


def _dispatch_sub_queries(state: AgentState):
    """Fan out each planned sub-query into a parallel ``retrieve_subquery`` branch."""
    sub_queries = state.get("sub_queries") or [state["question"]]
    plan_id = state.get("plan_id") or str(uuid.uuid4())
    session_id = state.get("session_id", settings.default_corpus_namespace)
    return [
        Send(
            "retrieve_subquery",
            {
                "plan_id": plan_id,
                "sub_query": sq,
                "session_id": session_id,
            },
        )
        for sq in sub_queries
    ]


def _make_retrieve_subquery(retriever: HybridRetriever, analyzer_chain, *, ranker: Any | None = None):
    """Parallel branch node: filter → hybrid search → FlashRank against its own sub-query."""
    from flashrank import Ranker, RerankRequest

    active_ranker = ranker if ranker is not None else _get_shared_ranker(Ranker)

    def retrieve_subquery(payload: dict[str, Any]) -> dict[str, Any]:
        sq = payload["sub_query"]
        session_id = payload["session_id"]
        plan_id = payload["plan_id"]
        try:
            analysis = analyzer_chain.invoke({"question": sq})
            sq_filters = build_retrieval_filters(analysis)
        except Exception:
            sq_filters = None

        docs = _call_retriever_with_namespaces(retriever, sq, session_id, sq_filters)
        scored = _score_group(active_ranker, RerankRequest, sq, docs)
        kept = _filter_scored_group(
            scored,
            threshold=settings.rerank_score_threshold,
            relative_cutoff=settings.rerank_relative_cutoff,
        )[: settings.rerank_top_n]
        return {
            "sub_query_results": [{
                "plan_id": plan_id,
                "sub_query": sq,
                "filters": sq_filters,
                "scored_docs": kept,
            }]
        }

    return retrieve_subquery


def merge_subqueries(state: AgentState) -> AgentState:
    """Merge parallel sub-query branch outputs for the active ``plan_id``."""
    plan_id = state.get("plan_id")
    raw_results = [
        item for item in state.get("sub_query_results", [])
        if item.get("plan_id") == plan_id
    ]
    groups = [item.get("scored_docs", []) for item in raw_results]
    merged_filters = merge_retrieval_filters([item.get("filters") for item in raw_results])
    documents, relevance_scores = _round_robin_merge(groups, top_n=settings.rerank_complex_top_n)
    citations = build_structured_citations(documents)

    return {
        "documents": documents,
        "all_documents": documents,
        "citations": citations,
        "relevance_scores": relevance_scores,
        "active_filters": merged_filters or {},
    }


def _make_retrieve(retriever: HybridRetriever, analyzer_chain):
    """Single-query retrieval node (simple path, retries, and post-web loops)."""

    def retrieve(state: AgentState) -> AgentState:
        route = state.get("route", "simple")
        session_id = state.get("session_id", settings.default_corpus_namespace)
        retry_count = state.get("retry_count", 0)
        web_search_attempted = state.get("web_search_attempted", False)
        sub_queries = state.get("sub_queries") or []

        def _extract_filters(query: str) -> dict[str, Any] | None:
            try:
                return build_retrieval_filters(analyzer_chain.invoke({"question": query}))
            except Exception:
                return None

        use_sub_queries = (
            route == "complex"
            and bool(sub_queries)
            and retry_count == 0
            and not web_search_attempted
        )
        if use_sub_queries:
            documents: list[Document] = []
            collected_filters: list[dict[str, Any] | None] = []
            for sq in sub_queries:
                sq_filters = _extract_filters(sq)
                collected_filters.append(sq_filters)
                for doc in _call_retriever_with_namespaces(retriever, sq, session_id, sq_filters):
                    documents.append(
                        Document(page_content=doc.page_content, metadata={**doc.metadata, _SUB_QUERY_META_KEY: sq})
                    )
            documents = _deduplicate_documents(documents)
            return {
                "documents": documents,
                "all_documents": documents,
                "active_filters": merge_retrieval_filters(collected_filters) or {},
            }

        current_query = state.get("current_query", state["question"])
        filters = _extract_filters(current_query)
        documents = _call_retriever_with_namespaces(retriever, current_query, session_id, filters)
        return {
            "documents": documents,
            "all_documents": documents,
            "active_filters": filters or {},
        }

    return retrieve


def _make_rerank_documents(ranker: Any | None = None):
    from flashrank import Ranker, RerankRequest

    active_ranker = ranker if ranker is not None else _get_shared_ranker(Ranker)

    def rerank_documents(state: AgentState) -> AgentState:
        question = state.get("current_query", state["question"])
        documents = state.get("documents", [])
        if not documents:
            return {"documents": [], "all_documents": [], "citations": [], "relevance_scores": []}

        top_n = settings.rerank_top_n
        threshold = settings.rerank_score_threshold
        upload_floor = settings.rerank_upload_fallback_threshold
        active_filters = state.get("active_filters", {})
        is_upload_query = active_filters.get("type") == "user_upload"

        grouped: dict[str, list[Document]] = {}
        has_sub_queries = any(_SUB_QUERY_META_KEY in d.metadata for d in documents)
        if has_sub_queries:
            for doc in documents:
                grouped.setdefault(str(doc.metadata.get(_SUB_QUERY_META_KEY) or question), []).append(doc)
        else:
            grouped[question] = documents

        active_top_n = (
            settings.rerank_complex_top_n
            if (has_sub_queries or state.get("route") == "complex")
            else top_n
        )

        group_ranked: list[list[tuple[Document, float]]] = []
        for group_query, group_docs in grouped.items():
            scored = _score_group(active_ranker, RerankRequest, group_query, group_docs)
            filtered = _filter_scored_group(
                scored,
                threshold=threshold,
                relative_cutoff=settings.rerank_relative_cutoff,
                is_upload_query=is_upload_query,
                upload_floor=upload_floor,
            )
            group_ranked.append(filtered)

        relevant_docs, relevance_scores = _round_robin_merge(group_ranked, top_n=active_top_n)
        return {
            "documents": relevant_docs,
            "all_documents": relevant_docs,
            "citations": build_structured_citations(relevant_docs),
            "relevance_scores": relevance_scores,
        }

    return rerank_documents


def _make_rewrite_query(rewriter_chain):
    def rewrite_query(state: AgentState) -> AgentState:
        current_query = state.get("current_query", state["question"])
        retry_count = state.get("retry_count", 0)
        failed_docs = state.get("documents", [])
        failed_context = (
            "\n---\n".join(doc.page_content[:500] for doc in failed_docs[:3])
            if failed_docs
            else "No documents were retrieved."
        )
        try:
            rewritten = rewriter_chain.invoke({
                "question": current_query,
                "failed_context": failed_context,
            }).strip() or current_query
        except Exception:
            logger.exception("Rewriter chain failed — keeping original query.")
            rewritten = current_query

        return {"current_query": rewritten, "retry_count": retry_count + 1}

    return rewrite_query


def _make_generate(generator_chain):
    def generate(state: AgentState) -> AgentState:
        question = state["question"]
        docs_for_generation = state.get("documents") or state.get("all_documents") or []
        if not docs_for_generation:
            draft = (
                "I don't have enough information to answer this question. "
                "No relevant documents were found in the knowledge base. "
                "Please try rephrasing your question or ingesting relevant documents."
            )
            return {"draft_generation": draft, "citations": []}

        citations = state.get("citations") or build_structured_citations(docs_for_generation)
        effective_docs = list(docs_for_generation)

        from finsight.tools.calculator import maybe_evaluate_query_math

        calc_result = maybe_evaluate_query_math(question)
        calc_added = False
        if calc_result is not None and not any(d.metadata.get("source") == "calculator:ast" for d in effective_docs):
            calc_doc = Document(
                page_content=f"Deterministic AST Calculation: {calc_result.formula_summary}",
                metadata={
                    "source": "calculator:ast",
                    "title": "Deterministic Financial Calculator",
                    "type": "calculation",
                    "trust_tier": "deterministic_math",
                },
            )
            effective_docs.append(calc_doc)
            citations = build_structured_citations(effective_docs)
            calc_added = True

        context = format_documents_context(effective_docs)
        try:
            draft = normalize_citation_tags(
                generator_chain.invoke({"question": question, "context": context})
            )
        except Exception:
            logger.exception("Generator chain failed.")
            draft = "I encountered an error while generating the answer. Please try again."

        out: AgentState = {"draft_generation": draft, "citations": citations}
        if calc_added:
            out["documents"] = effective_docs
            out["all_documents"] = effective_docs
        return out

    return generate


def _make_verify_answer(answer_grader):
    """Two-stage verifier: deterministic citation/numeric check -> LLM grader."""

    def verify_answer(state: AgentState) -> AgentState:
        draft = state.get("draft_generation", "")
        question = state["question"]
        docs = state.get("documents") or state.get("all_documents") or []
        citations = state.get("citations") or build_structured_citations(docs)
        stripped = draft.strip()

        has_lack_phrase = any(phrase in stripped.lower() for phrase in _LACK_PHRASES)
        if not stripped or (has_lack_phrase and len(stripped) < 200):
            return {
                "verification_passed": False,
                "verification_reason": "Draft lacked sufficient information.",
            }

        # Stage 1: Programmatic citation & numeric exactness check (zero LLM cost).
        numeric_report = verify_citations_and_numbers(
            draft,
            citations,
            docs,
            require_citations=True,
        )
        if not numeric_report.passed:
            logger.warning("Programmatic verification failed: %s", numeric_report.reasoning)
            return {
                "verification_passed": False,
                "verification_reason": numeric_report.reasoning,
            }

        # Stage 2: Context-aware LLM groundedness & completeness check.
        context = format_documents_context(docs) if docs else "No retrieved context."
        try:
            res = answer_grader.invoke({
                "question": question,
                "context": context,
                "generation": draft,
            })
            score = res.get("score", "no")
            supported = res.get("supported", score == "yes")
            answers_question = res.get("answers_question", score == "yes")
            passed = score == "yes" and bool(supported) and bool(answers_question)
            return {
                "verification_passed": passed,
                "verification_reason": str(res.get("reasoning", "")),
            }
        except Exception:
            logger.exception("Answer grader failed; failing closed to unverified.")
            return {
                "verification_passed": False,
                "verification_reason": "Verification grader errored.",
            }

    return verify_answer


def _make_finalize_answer(
    *,
    prompt_fingerprint: str = "",
    model_fingerprint: str = "",
):
    def finalize_answer(state: AgentState, config: RunnableConfig = None) -> AgentState:  # type: ignore[assignment]
        draft = normalize_citation_tags(state.get("draft_generation", "").strip())
        passed = bool(state.get("verification_passed", False))
        documents = state.get("documents") or state.get("all_documents") or []
        citations = state.get("citations") or build_structured_citations(documents)
        route = state.get("route", "simple")
        question = state["question"]
        disable_cache = bool((config or {}).get("configurable", {}).get("disable_cache", False))

        final_answer = draft or "No answer generated."
        if passed and documents and not disable_cache:
            query_cache.set(
                question,
                final_answer,
                [
                    {"page_content": doc.page_content, "metadata": doc.metadata}
                    for doc in documents
                ],
                scope_id=state.get("session_id"),
                expected_revision=state.get("cache_revision"),
                prompt_fingerprint=prompt_fingerprint,
                model_fingerprint=model_fingerprint,
                route=route,
                citations=citations,
                ttl_seconds=ttl_for_route(route, is_live_query=should_use_market_data(question)),
            )

        return {
            "generation": final_answer,
            "citations": citations,
            "chat_history": [AIMessage(content=final_answer)],
        }

    return finalize_answer


# ======================================================================
# Edge / Conditional Functions
# ======================================================================

def _should_retrieve_or_plan(
    state: AgentState,
) -> Literal["retrieve", "plan_query", "market_data_node", "surf_and_ingest_node", "END"]:
    route = state.get("route", "simple")
    if route == "cached" and state.get("generation"):
        return "END"
    if route == "out_of_domain" and state.get("generation"):
        return "END"
    if route == "market_data":
        return "market_data_node"
    if route == "explicit_web_search":
        return "surf_and_ingest_node"
    if route == "complex":
        return "plan_query"
    return "retrieve"


def _after_market_data(state: AgentState) -> Literal["generate", "retrieve"]:
    return "generate" if state.get("documents") else "retrieve"


def _should_generate_or_rewrite(state: AgentState) -> Literal["generate", "rewrite_query", "ask_human_consent"]:
    if state.get("documents"):
        return "generate"
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)
    if retry_count >= max_retries:
        return "generate" if state.get("web_search_attempted") else "ask_human_consent"
    return "rewrite_query"


def _route_after_verification(state: AgentState) -> Literal["finalize_answer", "rewrite_query", "ask_human_consent"]:
    if state.get("verification_passed", False):
        return "finalize_answer"
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)
    if retry_count < max_retries:
        return "rewrite_query"
    if not state.get("web_search_attempted"):
        return "ask_human_consent"
    return "finalize_answer"


def ask_human_consent(state: AgentState, config: RunnableConfig) -> AgentState:
    from langgraph.types import interrupt

    configurable = config.get("configurable", {})
    if configurable.get("disable_web_search", False):
        return {
            "human_consent": False,
            "consent_cancelled": False,
            "web_search_attempted": True,
        }

    if configurable.get("skip_human_consent", False):
        return {
            "human_consent": True,
            "consent_cancelled": False,
            "web_search_used": True,
        }

    current_query = state.get("current_query") or state.get("question", "your question")
    original_question = state.get("question", "")
    if current_query.strip().lower() != original_question.strip().lower():
        message = (
            "I couldn't find relevant documents in my knowledge base.\n\n"
            f"I interpreted your question as:\n**\"{current_query}\"**\n\n"
            "Is this correct? If yes, I'll search the web to find this information."
        )
    else:
        message = (
            f"I couldn't find relevant documents for:\n**\"{current_query}\"**\n\n"
            "Should I search the web to find this information?"
        )

    consent = interrupt(message)
    edited_query: str | None = None
    approved = consent is True or consent == "proceed"
    if isinstance(consent, dict):
        approved = bool(consent.get("proceed", False))
        raw_edited = consent.get("edited_query")
        if isinstance(raw_edited, str) and raw_edited.strip():
            edited_query = raw_edited.strip()[:350]

    if approved:
        update: AgentState = {
            "human_consent": True,
            "consent_cancelled": False,
            "web_search_used": True,
        }
        if edited_query:
            update["question"] = edited_query
            update["current_query"] = edited_query
        return update
    cancel_msg = "Search cancelled by user."
    return {
        "human_consent": False,
        "consent_cancelled": True,
        "generation": cancel_msg,
        "chat_history": [AIMessage(content=cancel_msg)],
    }


def _make_surf_and_ingest_node(analyzer_chain):
    def surf_and_ingest_node(state: AgentState) -> AgentState:
        from finsight.tools.web_surfer import surf_and_ingest

        original_query = state["question"]
        search_query = original_query[:350]
        session_id = state.get("session_id", settings.default_corpus_namespace)

        company_name: str | None = None
        ticker: str | None = None
        try:
            analysis = analyzer_chain.invoke({"question": search_query})
            company_name = analysis.get("company_name")
            ticker = normalize_ticker(
                ticker=analysis.get("ticker"),
                company_name=company_name,
            )
            optimized_query = analysis.get("optimized_search_query")
            if optimized_query:
                search_query = optimized_query[:350]
        except Exception:
            logger.warning("Analyzer failed in surf_and_ingest_node; using raw query.")

        extra_metadata: dict[str, Any] = {}
        if company_name:
            extra_metadata["company_name"] = company_name
        if ticker:
            extra_metadata["ticker"] = ticker

        ingested_docs = surf_and_ingest(
            search_query,
            namespace=session_id,
            extra_metadata=extra_metadata,
        )
        logger.info("Successfully ingested %d chunks to Pinecone.", len(ingested_docs))
        return {
            "retry_count": 0,
            "current_query": search_query,
            "web_search_attempted": True,
            "web_search_used": True,
            "cache_revision": query_cache.get_scope_revision(session_id),
        }

    return surf_and_ingest_node


def _should_surf_or_end(state: AgentState) -> Literal["surf_and_ingest_node", "END"]:
    if state.get("human_consent") and not state.get("consent_cancelled"):
        return "surf_and_ingest_node"
    return "END"


# ======================================================================
# Graph Builder
# ======================================================================

def build_rag_agent(
    retriever: HybridRetriever,
    llm: BaseChatModel,
    small_llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    max_retries: int = 3,
    checkpointer: Any | None = None,
    ranker: Any | None = None,
    market_snapshot_fn: Any | None = None,
):
    """Build and compile the parallel Corrective RAG LangGraph agent."""
    routing_llm = small_llm or fallback_llm or llm
    planning_llm = small_llm or fallback_llm or llm
    grading_llm = small_llm or fallback_llm or llm

    router_chain = build_router_chain(routing_llm)
    planner_chain = build_planner_chain(planning_llm)
    rewriter_chain = build_rewriter_chain(planning_llm)
    generator_chain = build_generator_chain(llm)
    analyzer_chain = build_query_analyzer_chain(routing_llm)
    condenser_chain = build_condense_question_chain(routing_llm)
    conversational_chain = build_conversational_chain(routing_llm)
    answer_grader_chain = build_answer_grader_chain(grading_llm)

    prompt_fingerprint = compute_prompt_fingerprint()
    model_fingerprint = compute_model_fingerprint(generator_chain)

    route_query = _make_route_query(
        router_chain,
        conversational_chain,
        prompt_fingerprint=prompt_fingerprint,
        model_fingerprint=model_fingerprint,
        default_max_retries=max_retries,
    )
    market_data_node = _make_market_data_node(analyzer_chain, snapshot_fn=market_snapshot_fn)
    plan_query = _make_plan_query(planner_chain)
    retrieve_subquery = _make_retrieve_subquery(retriever, analyzer_chain, ranker=ranker)
    retrieve = _make_retrieve(retriever, analyzer_chain)
    rerank_documents = _make_rerank_documents(ranker=ranker)
    rewrite_query = _make_rewrite_query(rewriter_chain)
    generate = _make_generate(generator_chain)
    verify_answer = _make_verify_answer(answer_grader_chain)
    finalize_answer = _make_finalize_answer(
        prompt_fingerprint=prompt_fingerprint,
        model_fingerprint=model_fingerprint,
    )
    surf_and_ingest_node = _make_surf_and_ingest_node(analyzer_chain)

    def condense_question(state: AgentState) -> AgentState:
        history = state.get("chat_history", [])
        question = state["question"]
        if not history or len(history) <= 1:
            return {"question": question, "original_question": question}
        past_history = history[:-1]
        history_str = "\n".join(
            f"{'Human' if msg.type == 'human' else 'AI'}: {msg.content}"
            for msg in past_history[-4:]
        )
        try:
            condensed = condenser_chain.invoke({
                "chat_history": history_str,
                "question": question,
            }).strip() or question
        except Exception:
            logger.exception("Condenser failed — using raw question.")
            condensed = question
        return {"question": condensed, "original_question": question}

    workflow = StateGraph(AgentState)
    workflow.add_node("condense_question", condense_question)
    workflow.add_node("route_query", route_query)
    workflow.add_node("market_data_node", market_data_node)
    workflow.add_node("plan_query", plan_query)
    workflow.add_node("retrieve_subquery", retrieve_subquery)
    workflow.add_node("merge_subqueries", merge_subqueries)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("rerank_documents", rerank_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate", generate)
    workflow.add_node("verify_answer", verify_answer)
    workflow.add_node("finalize_answer", finalize_answer)
    workflow.add_node("ask_human_consent", ask_human_consent)
    workflow.add_node("surf_and_ingest_node", surf_and_ingest_node)

    workflow.set_entry_point("condense_question")
    workflow.add_edge("condense_question", "route_query")

    workflow.add_conditional_edges(
        "route_query",
        _should_retrieve_or_plan,
        {
            "retrieve": "retrieve",
            "plan_query": "plan_query",
            "market_data_node": "market_data_node",
            "surf_and_ingest_node": "surf_and_ingest_node",
            "END": END,
        },
    )
    workflow.add_conditional_edges(
        "market_data_node",
        _after_market_data,
        {"generate": "generate", "retrieve": "retrieve"},
    )
    # Parallel fan-out via LangGraph Send()
    workflow.add_conditional_edges("plan_query", _dispatch_sub_queries, ["retrieve_subquery"])
    workflow.add_edge("retrieve_subquery", "merge_subqueries")
    workflow.add_conditional_edges(
        "merge_subqueries",
        _should_generate_or_rewrite,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "ask_human_consent": "ask_human_consent",
        },
    )

    workflow.add_edge("retrieve", "rerank_documents")
    workflow.add_conditional_edges(
        "rerank_documents",
        _should_generate_or_rewrite,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "ask_human_consent": "ask_human_consent",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_conditional_edges(
        "ask_human_consent",
        _should_surf_or_end,
        {"surf_and_ingest_node": "surf_and_ingest_node", "END": END},
    )
    workflow.add_edge("surf_and_ingest_node", "retrieve")
    workflow.add_edge("generate", "verify_answer")
    workflow.add_conditional_edges(
        "verify_answer",
        _route_after_verification,
        {
            "finalize_answer": "finalize_answer",
            "rewrite_query": "rewrite_query",
            "ask_human_consent": "ask_human_consent",
        },
    )
    workflow.add_edge("finalize_answer", END)

    if checkpointer is None:
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
        checkpointer = SqliteSaver(conn)

    compiled_graph = workflow.compile(checkpointer=checkpointer)
    logger.info("Parallel RAG agent graph compiled successfully (max_retries=%d).", max_retries)
    return compiled_graph

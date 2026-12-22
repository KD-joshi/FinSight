"""LangGraph-based Agentic RAG pipeline for financial research & SEC filings.

Implements Corrective RAG (CRAG) with FlashRank reranking, query rewriting,
optional query decomposition, context-aware answer verification, and
human-in-the-loop web search.

Graph Flow::

    START
      │
      ▼
    condense_question ──► route_query ──► complexity?
                            │         │            │
                            │ cached  │ simple     │ complex
                            │ / ood   ▼            ▼
                            ▼       retrieve    plan_query
                           END        │            │
                                      │            ▼
                                      │        retrieve (per sub-query on first pass)
                                      │            │
                                      ▼◄───────────┘
                                  rerank_documents (FlashRank, per sub-query when complex)
                                      │
                                      ▼
                                  relevant docs?
                                    │       │          │
                                    │ yes   │ no       │ no (exhausted retries)
                                    ▼       ▼          ▼
                                 generate  rewrite   ask_human_consent
                                 (draft)    │          │
                                    │       ▼          ▼
                                    ▼    retrieve   surf_and_ingest_node
                              verify_answer            │
                                │     │     │          ▼
                                │ok   │no   │no     retrieve (loop back)
                                ▼     ▼     ▼
                          finalize  rewrite ask_human_consent
                          _answer
                             │
                             ▼
                            END
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from typing import Annotated, Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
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
from finsight.rag.retriever import HybridRetriever
from finsight.utils.query_cache import query_cache

logger = logging.getLogger(__name__)

_SUB_QUERY_META_KEY = "_sub_query"
_MAX_CONTEXT_CHARS = 16000

_FRESH_SEARCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(search|browse|look\s*up)\s+(the\s+)?(web|online|internet)\b", re.IGNORECASE),
    re.compile(r"\b(web\s+search|search\s+online|google\s+this)\b", re.IGNORECASE),
    re.compile(r"\b(latest|today'?s?|right\s+now|real[- ]time|breaking)\b", re.IGNORECASE),
    re.compile(
        r"\bcurrent\s+(stock\s+price|share\s+price|price|quote|market\s+cap|news|valuation|rate|yield)\b",
        re.IGNORECASE,
    ),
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
    """Extract a human-readable model name from any LangChain LLM/chain object."""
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
    """Return True when the user explicitly requests fresh/live/web information.

    Uses targeted word-boundary patterns so accounting terms like
    "current ratio", "current assets", and "current liabilities" still hit cache.
    """
    if not question:
        return False
    return any(pattern.search(question) for pattern in _FRESH_SEARCH_PATTERNS)


def build_retrieval_filters(analysis: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate query analyzer output into a Pinecone/BM25-compatible metadata filter.

    Handles both ``ticker`` (written by SEC EDGAR ingestion) and ``company_name``
    (written by web ingestion), plus optional ``fiscal_year`` and ``type``.
    """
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
        # Allow untagged web/upload chunks that have neither field populated.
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
    """Remove duplicate documents using deterministic SHA-256 content keys."""
    seen: set[str] = set()
    unique: list[Document] = []

    for doc in documents:
        key = doc_content_key(doc)
        if key not in seen:
            seen.add(key)
            unique.append(doc)

    if len(unique) < len(documents):
        logger.debug("Deduplicated %d → %d documents.", len(documents), len(unique))

    return unique


def format_documents_context(
    documents: list[Document],
    *,
    max_chars: int = _MAX_CONTEXT_CHARS,
) -> str:
    """Format documents with citation headers while enforcing a character budget."""
    context_parts: list[str] = []
    total_chars = 0

    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source") or doc.metadata.get("source_file") or f"Document {i}"
        filing_type = doc.metadata.get("filing_type", "")
        ticker = doc.metadata.get("ticker", "")
        company = doc.metadata.get("company") or doc.metadata.get("company_name", "")
        fiscal_year = doc.metadata.get("fiscal_year", "")
        section = doc.metadata.get("section") or doc.metadata.get("section_item", "")

        header_parts = [f"[Document {i}]"]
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

        part = f"{' | '.join(header_parts)}\n{doc.page_content}"
        if total_chars + len(part) > max_chars and context_parts:
            logger.debug("Context budget (%d chars) reached at document %d.", max_chars, i)
            break
        context_parts.append(part)
        total_chars += len(part)

    return "\n\n---\n\n".join(context_parts)


def compute_prompt_fingerprint() -> str:
    """Hash all prompts plus RAG chunking/embedding/reranker config for cache invalidation."""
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
    """Hash model configuration affecting generation output."""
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
    """Return a copy of ``doc`` without internal transient metadata keys."""
    if _SUB_QUERY_META_KEY not in doc.metadata:
        return doc
    clean_meta = {k: v for k, v in doc.metadata.items() if k != _SUB_QUERY_META_KEY}
    return Document(page_content=doc.page_content, metadata=clean_meta)


# ======================================================================
# Agent State
# ======================================================================

class AgentState(TypedDict, total=False):
    """State maintained across the agentic RAG loop."""

    chat_history: Annotated[list[Any], add_messages]
    session_id: str
    question: str
    original_question: str
    sub_queries: list[str]
    current_query: str
    documents: list[Document]
    all_documents: list[Document]
    draft_generation: str
    generation: str
    verification_passed: bool
    verification_reason: str
    relevance_scores: list[dict[str, Any]]
    retry_count: int
    max_retries: int
    route: Literal["simple", "complex", "cached", "out_of_domain", "explicit_web_search"]
    cache_revision: int
    error: str
    active_filters: dict[str, Any]
    human_consent: bool
    web_search_attempted: bool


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
    """Create the route_query node function."""

    def route_query(state: AgentState) -> AgentState:
        """Classify query complexity and check session cache."""
        question = state["question"]
        max_retries = state.get("max_retries", default_max_retries)
        logger.info("Routing query: %.120s", question)

        raw_query = state.get("original_question", question)
        force_fresh_search = should_bypass_cache(raw_query)

        cache_revision, cached = query_cache.lookup(
            question,
            scope_id=state.get("session_id"),
            prompt_fingerprint=prompt_fingerprint,
            model_fingerprint=model_fingerprint,
            bypass=force_fresh_search,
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
                    logger.info("Using cached final answer for session %s.", state.get("session_id"))
                    return {
                        "route": "cached",
                        "current_query": question,
                        "generation": cached["answer"],
                        "draft_generation": cached["answer"],
                        "documents": cached_documents,
                        "all_documents": cached_documents,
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
            logger.info("Query routed as '%s': %s", route, result.get("reasoning", ""))
        except Exception:
            logger.exception("Router chain failed — defaulting to 'simple'.")
            route = "simple"

        if route == "explicit_web_search":
            logger.info("User explicitly requested web search — bypassing retrieval and consent.")
            return {
                "route": "explicit_web_search",
                "current_query": question,
                "retry_count": 0,
                "max_retries": max_retries,
                "all_documents": [],
                "documents": [],
                "draft_generation": "",
                "generation": "",
                "web_search_attempted": False,
                "human_consent": True,
                "cache_revision": cache_revision,
            }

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
            "draft_generation": "",
            "generation": "",
            "verification_passed": False,
            "verification_reason": "",
            "web_search_attempted": False,
            "cache_revision": cache_revision,
        }

    return route_query


def _make_plan_query(planner_chain):
    """Create the plan_query node function."""

    def plan_query(state: AgentState) -> AgentState:
        """Decompose a complex query into simpler sub-queries."""
        question = state["question"]
        logger.info("[plan_query] LLM: %s", _get_llm_name(planner_chain))

        try:
            result = planner_chain.invoke({"question": question})
            sub_queries = result.get("sub_queries") or [question]
            logger.info("Decomposed into %d sub-queries.", len(sub_queries))
        except Exception:
            logger.exception("Planner chain failed — using original query.")
            sub_queries = [question]

        return {
            "sub_queries": sub_queries,
            "current_query": sub_queries[0],
            "retry_count": 0,
        }

    return plan_query


def _make_retrieve(retriever: HybridRetriever, analyzer_chain):
    """Create the retrieve node function."""

    def retrieve(state: AgentState) -> AgentState:
        """Retrieve documents for simple, complex, retry, or post-web queries."""
        route = state.get("route", "simple")
        session_id = state.get("session_id", settings.default_corpus_namespace)
        retry_count = state.get("retry_count", 0)
        web_search_attempted = state.get("web_search_attempted", False)
        sub_queries = state.get("sub_queries") or []

        def _extract_filters(query: str) -> dict[str, Any] | None:
            try:
                analysis = analyzer_chain.invoke({"question": query})
                return build_retrieval_filters(analysis)
            except Exception:
                logger.warning("Query analyzer failed for '%.80s'; proceeding unfiltered.", query)
                return None

        # Only fan out over planned sub_queries on the initial complex pass.
        # Retries and post-web loops must use the updated current_query.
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
                logger.info("Retrieving for sub-query: %.120s with filters %s", sq, sq_filters)
                results = retriever.retrieve(
                    sq,
                    namespace=session_id,
                    top_k=40,
                    filter=sq_filters,
                    vector_weight=40,
                )
                for doc in results:
                    tagged = Document(
                        page_content=doc.page_content,
                        metadata={**doc.metadata, _SUB_QUERY_META_KEY: sq},
                    )
                    documents.append(tagged)

            documents = _deduplicate_documents(documents)
            merged = merge_retrieval_filters(collected_filters)
            logger.info(
                "Complex retrieval: %d deduplicated candidates across %d sub-queries.",
                len(documents),
                len(sub_queries),
            )
            return {
                "documents": documents,
                "all_documents": documents,
                "active_filters": merged or {},
            }

        current_query = state.get("current_query", state["question"])
        filters = _extract_filters(current_query)
        logger.info("Retrieving for query: %.120s with filters %s", current_query, filters)
        documents = retriever.retrieve(
            current_query,
            namespace=session_id,
            top_k=40,
            filter=filters,
            vector_weight=40,
        )
        return {
            "documents": documents,
            "all_documents": documents,
            "active_filters": filters or {},
        }

    return retrieve


def _score_group(
    ranker: Any,
    rerank_request_cls: Any,
    query: str,
    docs: list[Document],
) -> list[tuple[Document, float]]:
    """Score a group of documents against a specific query using FlashRank."""
    if not docs:
        return []
    passages = [
        {"id": i, "text": doc.page_content, "meta": doc.metadata}
        for i, doc in enumerate(docs)
    ]
    request = rerank_request_cls(query=query, passages=passages)
    try:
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


def _make_rerank_documents(ranker: Any | None = None):
    """Create the rerank_documents node function.

    Reranks retrieved documents using FlashRank (up to ``settings.rerank_top_n``
    documents scoring at least ``settings.rerank_score_threshold``). For complex
    queries tagged with ``_sub_query``, each sub-query group is scored against
    its own query and round-robin merged so secondary entities are not dropped.
    """
    from flashrank import Ranker, RerankRequest

    active_ranker = ranker if ranker is not None else Ranker()

    def rerank_documents(state: AgentState) -> AgentState:
        """Rerank retrieved candidates and keep top relevant documents."""
        question = state.get("current_query", state["question"])
        documents = state.get("documents", [])

        if not documents:
            return {"documents": [], "all_documents": [], "relevance_scores": []}

        top_n = settings.rerank_top_n
        threshold = settings.rerank_score_threshold
        upload_floor = settings.rerank_upload_fallback_threshold
        active_filters = state.get("active_filters", {})
        is_upload_query = active_filters.get("type") == "user_upload"

        # Group by sub-query when available (complex initial pass).
        grouped: dict[str, list[Document]] = {}
        has_sub_queries = any(_SUB_QUERY_META_KEY in d.metadata for d in documents)
        if has_sub_queries:
            for doc in documents:
                group_key = str(doc.metadata.get(_SUB_QUERY_META_KEY) or question)
                grouped.setdefault(group_key, []).append(doc)
        else:
            grouped[question] = documents

        logger.info("Reranking %d documents across %d query group(s).", len(documents), len(grouped))

        group_ranked: list[list[tuple[Document, float]]] = []
        for group_query, group_docs in grouped.items():
            scored = _score_group(active_ranker, RerankRequest, group_query, group_docs)
            filtered: list[tuple[Document, float]] = []
            for doc, score in scored:
                doc_type = doc.metadata.get("type")
                if score < threshold:
                    if is_upload_query and doc_type == "user_upload" and score >= upload_floor:
                        pass
                    else:
                        logger.debug("Discarding doc (score %.4f < %.2f)", score, threshold)
                        continue
                filtered.append((doc, score))
            group_ranked.append(filtered)

        # Round-robin merge so every sub-query retains top evidence.
        relevant_docs: list[Document] = []
        relevance_scores: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        position = 0

        while len(relevant_docs) < top_n:
            progressed = False
            for ranked_list in group_ranked:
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

        logger.info("Reranking complete: kept top %d documents.", len(relevant_docs))
        return {
            "documents": relevant_docs,
            "all_documents": relevant_docs,
            "relevance_scores": relevance_scores,
        }

    return rerank_documents


def _make_rewrite_query(rewriter_chain):
    """Create the rewrite_query node function."""

    def rewrite_query(state: AgentState) -> AgentState:
        """Rewrite the query to improve retrieval on the next attempt."""
        current_query = state.get("current_query", state["question"])
        retry_count = state.get("retry_count", 0)
        logger.info("[rewrite_query] LLM: %s", _get_llm_name(rewriter_chain))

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
            }).strip()
            if not rewritten:
                rewritten = current_query
        except Exception:
            logger.exception("Rewriter chain failed — keeping original query.")
            rewritten = current_query

        return {
            "current_query": rewritten,
            "retry_count": retry_count + 1,
        }

    return rewrite_query


def _make_generate(generator_chain):
    """Create the generate node function (writes transient draft_generation only)."""

    def generate(state: AgentState) -> AgentState:
        """Generate a cited draft answer without polluting chat_history."""
        question = state["question"]
        docs_for_generation = state.get("documents") or state.get("all_documents") or []
        logger.info("[generate] LLM: %s", _get_llm_name(generator_chain))

        if not docs_for_generation:
            logger.warning("No documents available for generation.")
            draft = (
                "I don't have enough information to answer this question. "
                "No relevant documents were found in the knowledge base. "
                "Please try rephrasing your question or ingesting relevant documents."
            )
            return {"draft_generation": draft}

        context = format_documents_context(docs_for_generation)
        logger.info("Generating draft from %d documents for: %.120s", len(docs_for_generation), question)

        try:
            draft = generator_chain.invoke({
                "question": question,
                "context": context,
            })
        except Exception:
            logger.exception("Generator chain failed.")
            draft = "I encountered an error while generating the answer. Please try again."

        return {"draft_generation": draft}

    return generate


def _make_verify_answer(answer_grader):
    """Create the verify_answer node checking faithfulness against context & completeness."""

    def verify_answer(state: AgentState) -> AgentState:
        draft = state.get("draft_generation", "")
        question = state["question"]
        docs = state.get("documents") or state.get("all_documents") or []
        stripped = draft.strip()

        has_lack_phrase = any(phrase in stripped.lower() for phrase in _LACK_PHRASES)
        if not stripped or (has_lack_phrase and len(stripped) < 200):
            logger.warning("Draft failed heuristic completeness check.")
            return {
                "verification_passed": False,
                "verification_reason": "Draft lacked sufficient information.",
            }

        context = format_documents_context(docs) if docs else "No retrieved context."
        try:
            logger.info("[verify_answer] LLM: %s", _get_llm_name(answer_grader))
            res = answer_grader.invoke({
                "question": question,
                "context": context,
                "generation": draft,
            })
            score = res.get("score", "no")
            supported = res.get("supported", score == "yes")
            answers_question = res.get("answers_question", score == "yes")
            passed = score == "yes" and bool(supported) and bool(answers_question)
            reason = str(res.get("reasoning", ""))
            logger.info(
                "Verification result: passed=%s (score=%s, supported=%s, answers=%s)",
                passed,
                score,
                supported,
                answers_question,
            )
            return {"verification_passed": passed, "verification_reason": reason}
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
    """Commit the accepted draft answer to chat_history and session cache."""

    def finalize_answer(state: AgentState) -> AgentState:
        draft = state.get("draft_generation", "").strip()
        passed = bool(state.get("verification_passed", False))
        documents = state.get("documents") or state.get("all_documents") or []
        question = state["question"]

        final_answer = draft or "No answer generated."
        if not passed and state.get("web_search_attempted"):
            logger.warning("Finalizing unverified answer after exhausting fallbacks.")

        if passed and documents:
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
            )

        return {
            "generation": final_answer,
            "chat_history": [AIMessage(content=final_answer)],
        }

    return finalize_answer


# ======================================================================
# Edge / Conditional Functions
# ======================================================================

def _should_retrieve_or_plan(state: AgentState) -> Literal["retrieve", "plan_query", "surf_and_ingest_node", "END"]:
    route = state.get("route", "simple")
    if route == "cached" and state.get("generation"):
        return "END"
    if route == "out_of_domain" and state.get("generation"):
        return "END"
    if route == "explicit_web_search":
        return "surf_and_ingest_node"
    if route == "complex":
        return "plan_query"
    return "retrieve"


def _should_generate_or_rewrite(state: AgentState) -> Literal["generate", "rewrite_query", "ask_human_consent"]:
    documents = state.get("documents", [])
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)

    if documents:
        return "generate"

    if retry_count >= max_retries:
        if state.get("web_search_attempted"):
            return "generate"
        return "ask_human_consent"

    return "rewrite_query"


def _route_after_verification(state: AgentState) -> Literal["finalize_answer", "rewrite_query", "ask_human_consent"]:
    if state.get("verification_passed", False):
        return "finalize_answer"

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)

    if retry_count < max_retries:
        logger.warning("Answer failed verification — retrying (%d/%d).", retry_count + 1, max_retries)
        return "rewrite_query"

    if not state.get("web_search_attempted"):
        logger.warning("Answer failed verification and retries exhausted — asking consent for web search.")
        return "ask_human_consent"

    logger.warning("Answer failed verification after all fallbacks — finalizing with current draft.")
    return "finalize_answer"


# ======================================================================
# Human-in-the-Loop & Web Search
# ======================================================================

def ask_human_consent(state: AgentState, config: RunnableConfig) -> AgentState:
    from langgraph.types import interrupt

    if config.get("configurable", {}).get("skip_human_consent", False):
        logger.info("TESTING MODE: Bypassing human consent and proceeding to web search.")
        return {"route": "surf"}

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

    if consent is True or consent == "proceed":
        return {"route": "surf"}
    cancel_msg = "Search cancelled by user."
    return {
        "route": "cancel",
        "generation": cancel_msg,
        "chat_history": [AIMessage(content=cancel_msg)],
    }


def _make_surf_and_ingest_node(analyzer_chain):
    """Create the web search & ingestion node reusing the 3-tier fallback analyzer."""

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

        logger.info("Executing surf_and_ingest for: %s (metadata=%s)", search_query, extra_metadata)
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
            "cache_revision": query_cache.get_scope_revision(session_id),
        }

    return surf_and_ingest_node


def _should_surf_or_end(state: AgentState) -> Literal["surf_and_ingest_node", "END"]:
    if state.get("route") == "surf":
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
):
    """Build and compile the Corrective RAG agent graph."""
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
    plan_query = _make_plan_query(planner_chain)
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

        logger.info("[condense_question] LLM: %s", _get_llm_name(condenser_chain))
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
    workflow.add_node("plan_query", plan_query)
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
            "surf_and_ingest_node": "surf_and_ingest_node",
            "END": END,
        },
    )
    workflow.add_edge("plan_query", "retrieve")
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
        {
            "surf_and_ingest_node": "surf_and_ingest_node",
            "END": END,
        },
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
    logger.info("RAG agent graph compiled successfully (max_retries=%d).", max_retries)
    return compiled_graph

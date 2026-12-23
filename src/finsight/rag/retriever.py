"""Hybrid retriever combining dense (Pinecone) and sparse (Postgres FTS / BM25) search.

Uses Reciprocal Rank Fusion (RRF) to merge ranked candidate lists across one or
more namespaces (e.g. shared ``sec_filings`` corpus + tenant session uploads).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from finsight.config import settings
from finsight.ingestion.metadata import doc_content_key

logger = logging.getLogger(__name__)


def build_retrieval_namespaces(
    session_namespace: str | None = None,
    *,
    include_shared_corpus: bool = True,
    extra_namespaces: list[str] | None = None,
) -> list[str]:
    """Build ordered, deduplicated namespaces (shared SEC corpus + session scope)."""
    namespaces: list[str] = []
    if include_shared_corpus and settings.default_corpus_namespace:
        namespaces.append(settings.default_corpus_namespace)
    if session_namespace and session_namespace not in namespaces:
        namespaces.append(session_namespace)
    for ns in extra_namespaces or []:
        if ns and ns not in namespaces:
            namespaces.append(ns)
    return namespaces or [settings.default_corpus_namespace]


class HybridRetriever:
    """Combines dense Pinecone vector search with sparse Postgres FTS or in-memory BM25."""

    def __init__(
        self,
        documents: list[Document] | None = None,
        k: int = 60,
        fts_search_fn: Callable[..., list[Document]] | None = None,
    ) -> None:
        self.documents = documents or []
        self.k = k
        self.fts_search_fn = fts_search_fn

        self.tokenized_docs: list[list[str]] = []
        self.bm25_index: BM25Okapi | None = None
        self._build_bm25_index(self.documents)

        logger.info(
            "HybridRetriever initialized (bm25_docs=%d, fts_enabled=%s, RRF k=%d)",
            len(self.documents),
            fts_search_fn is not None,
            k,
        )

    def _build_bm25_index(self, documents: list[Document]) -> None:
        if not documents:
            self.bm25_index = None
            return
        self.tokenized_docs = [self._tokenize(doc.page_content) for doc in documents]
        self.bm25_index = BM25Okapi(self.tokenized_docs)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[\w$][\w\-/.$]*", text.lower())

    def _vector_search(
        self,
        query: str,
        namespace: str,
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[Document]:
        from finsight.ingestion.vector_store import get_vector_store

        try:
            vector_store = get_vector_store(namespace)
            kwargs: dict[str, Any] = {"k": top_k}
            if filter_dict:
                kwargs["filter"] = filter_dict
            return vector_store.similarity_search(query, **kwargs)
        except Exception:
            logger.exception("Vector search failed for namespace '%s'.", namespace)
            return []

    def _fts_search(
        self,
        query: str,
        namespaces: list[str],
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[Document]:
        if self.fts_search_fn is None:
            return []
        try:
            return self.fts_search_fn(
                query=query,
                namespaces=namespaces,
                top_k=top_k,
                filter_dict=filter_dict,
            )
        except Exception:
            logger.warning("Postgres FTS sparse search failed; continuing with dense/BM25.", exc_info=True)
            return []

    def _bm25_search(
        self,
        query: str,
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[Document]:
        if self.bm25_index is None:
            return []
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores: np.ndarray = self.bm25_index.get_scores(query_tokens)
        ranked_indices = np.argsort(scores)[::-1]

        results: list[Document] = []
        for idx in ranked_indices:
            if len(results) >= top_k:
                break
            if scores[idx] <= 0:
                break
            doc = self.documents[idx]
            if filter_dict and not self._matches_filter(doc, filter_dict):
                continue
            results.append(doc)
        return results

    @staticmethod
    def _matches_filter(doc: Document, filter_dict: dict[str, Any]) -> bool:
        if not filter_dict:
            return True

        def _evaluate_condition(condition: dict[str, Any]) -> bool:
            for k, v in condition.items():
                if k == "$or":
                    if not isinstance(v, list) or not any(_evaluate_condition(sub) for sub in v):
                        return False
                elif k == "$and":
                    if not isinstance(v, list) or not all(_evaluate_condition(sub) for sub in v):
                        return False
                else:
                    doc_value = doc.metadata.get(k)
                    if isinstance(v, dict):
                        for op, op_val in v.items():
                            if op == "$exists":
                                if (doc_value is not None) != op_val:
                                    return False
                            elif op == "$eq":
                                if doc_value != op_val:
                                    return False
                            elif op == "$ne":
                                if doc_value == op_val:
                                    return False
                            elif op == "$in":
                                if doc_value not in op_val:
                                    return False
                            else:
                                return False
                    elif doc_value is None or doc_value != v:
                        return False
            return True

        return _evaluate_condition(filter_dict)

    def _reciprocal_rank_fusion(
        self,
        rankings: list[list[Document]],
        k: int = 60,
    ) -> list[Document]:
        rrf_scores: dict[str, tuple[Document, float]] = {}

        for ranking in rankings:
            for rank_position, doc in enumerate(ranking, start=1):
                doc_key = self._doc_key(doc)
                contribution = 1.0 / (k + rank_position)
                if doc_key in rrf_scores:
                    existing_doc, existing_score = rrf_scores[doc_key]
                    rrf_scores[doc_key] = (existing_doc, existing_score + contribution)
                else:
                    rrf_scores[doc_key] = (doc, contribution)

        sorted_docs = sorted(rrf_scores.values(), key=lambda item: item[1], reverse=True)
        return [
            Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "rrf_score": round(score, 6)},
            )
            for doc, score in sorted_docs
        ]

    @staticmethod
    def _doc_key(doc: Document) -> str:
        return doc_content_key(doc)

    def retrieve(
        self,
        query: str,
        namespace: str = "finsight",
        top_k: int = 5,
        filter: dict[str, Any] | None = None,  # noqa: A002
        vector_weight: int = 10,
        bm25_weight: int = 10,
        namespaces: list[str] | None = None,
    ) -> list[Document]:
        """Run dense search across namespaces plus sparse FTS/BM25 and fuse with RRF."""
        target_namespaces = namespaces or [namespace]
        logger.info("Hybrid retrieval for query: %.120s (namespaces=%s)", query, target_namespaces)

        rankings: list[list[Document]] = []
        for ns in target_namespaces:
            dense_hits = self._vector_search(query, ns, top_k=vector_weight, filter_dict=filter)
            if dense_hits:
                rankings.append(dense_hits)

        sparse_hits = self._fts_search(query, target_namespaces, top_k=bm25_weight, filter_dict=filter)
        if not sparse_hits:
            sparse_hits = self._bm25_search(query, top_k=bm25_weight, filter_dict=filter)
        if sparse_hits:
            rankings.append(sparse_hits)

        if not rankings:
            logger.warning("No candidates returned from dense or sparse retrievers.")
            return []

        if len(rankings) == 1:
            return rankings[0][:top_k]

        fused = self._reciprocal_rank_fusion(rankings=rankings, k=self.k)
        return fused[:top_k]

    def update_documents(self, new_documents: list[Document]) -> None:
        self.documents = new_documents
        self._build_bm25_index(new_documents)

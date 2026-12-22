"""Tests for HybridRetriever deduplication, metadata filters, and BM25 fallback."""

from __future__ import annotations

from langchain_core.documents import Document

from finsight.ingestion.metadata import doc_content_key, normalize_ticker
from finsight.rag.retriever import HybridRetriever


def test_doc_content_key_distinguishes_after_300_chars():
    prefix = "Standard SEC Form 10-K Header Boilerplate. " * 12  # > 500 chars
    doc_a = Document(page_content=prefix + "Apple revenue was $391B.", metadata={"source": "aapl"})
    doc_b = Document(page_content=prefix + "Tesla revenue was $97B.", metadata={"source": "aapl"})
    assert doc_content_key(doc_a) != doc_content_key(doc_b)
    assert doc_content_key(doc_a) == doc_content_key(doc_a)


def test_normalize_ticker():
    assert normalize_ticker(company_name="Apple Inc.") == "AAPL"
    assert normalize_ticker(company_name="Alphabet") == "GOOGL"
    assert normalize_ticker(ticker="$tsla") == "TSLA"
    assert normalize_ticker(company_name="Unknown Tiny Corp") is None


def test_matches_filter_operators():
    doc = Document(page_content="text", metadata={"ticker": "AAPL", "fiscal_year": "2024"})
    assert HybridRetriever._matches_filter(doc, {"ticker": "AAPL"}) is True
    assert HybridRetriever._matches_filter(doc, {"ticker": "MSFT"}) is False
    assert HybridRetriever._matches_filter(
        doc,
        {"$or": [{"ticker": "AAPL"}, {"company_name": {"$exists": False}}]},
    ) is True
    assert HybridRetriever._matches_filter(
        doc,
        {"$and": [{"ticker": "AAPL"}, {"fiscal_year": {"$in": ["2023", "2024"]}}]},
    ) is True
    assert HybridRetriever._matches_filter(doc, {"fiscal_year": {"$ne": "2024"}}) is False

"""Tests for deterministic vector IDs, store caching, and multi-namespace hybrid RRF."""

from __future__ import annotations

from langchain_core.documents import Document

from finsight.ingestion import vector_store
from finsight.rag.retriever import HybridRetriever, build_retrieval_namespaces


def test_make_chunk_id_is_deterministic_and_unique():
    id1 = vector_store.make_chunk_id("aapl-10k", "v1", 0)
    id2 = vector_store.make_chunk_id("aapl-10k", "v1", 0)
    id3 = vector_store.make_chunk_id("aapl-10k", "v1", 1)
    id4 = vector_store.make_chunk_id("aapl-10k", "v2", 0)
    assert id1 == id2
    assert len({id1, id3, id4}) == 3


def test_vector_store_client_is_cached_and_ingest_uses_deterministic_ids(monkeypatch):
    vector_store.clear_vector_store_cache()
    created = 0
    captured_ids: list[str] = []

    class FakeStore:
        def __init__(self, **kwargs):
            nonlocal created
            created += 1

        def add_documents(self, batch, ids=None):
            captured_ids.extend(ids or [])

    monkeypatch.setattr(vector_store.settings, "pinecone_api_key", "pc-key")
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: object())
    monkeypatch.setattr(vector_store, "PineconeVectorStore", FakeStore)
    monkeypatch.setattr(vector_store.query_cache, "bump_scope_revision", lambda ns: None)

    s1 = vector_store.get_vector_store("sec_filings")
    s2 = vector_store.get_vector_store("sec_filings")
    assert s1 is s2
    assert created == 1

    docs = [
        Document(page_content="chunk 0", metadata={"source_id": "docA", "chunk_index": 0}),
        Document(page_content="chunk 1", metadata={"source_id": "docA", "chunk_index": 1}),
    ]
    vector_store.ingest_documents(docs, namespace="sec_filings", version="v1")
    first_ids = list(captured_ids)
    captured_ids.clear()
    vector_store.ingest_documents(docs, namespace="sec_filings", version="v1")
    assert first_ids == captured_ids
    vector_store.clear_vector_store_cache()


def test_build_retrieval_namespaces_includes_shared_corpus_and_session():
    assert build_retrieval_namespaces("tenant:a:123") == ["sec_filings", "tenant:a:123"]
    assert build_retrieval_namespaces("sec_filings") == ["sec_filings"]


def test_hybrid_retriever_fuses_dense_and_postgres_fts_via_rrf(monkeypatch):
    doc_shared = Document(page_content="Apple FY2024 net sales were $391B", metadata={"source": "10k", "chunk_index": 1})
    doc_dense_only = Document(page_content="Apple product revenue overview", metadata={"source": "10k", "chunk_index": 2})
    doc_fts_only = Document(page_content="Exact ticker AAPL FY2024 footnote", metadata={"source": "10k", "chunk_index": 3})

    def fake_vector_search(self, query, namespace, top_k=10, filter_dict=None):
        return [doc_dense_only, doc_shared] if namespace == "sec_filings" else []

    def fake_fts_search(*, query, namespaces, top_k=10, filter_dict=None):
        assert namespaces == ["sec_filings", "tenant:a:123"]
        return [doc_shared, doc_fts_only]

    retriever = HybridRetriever(documents=[], k=60, fts_search_fn=fake_fts_search)
    monkeypatch.setattr(HybridRetriever, "_vector_search", fake_vector_search)

    results = retriever.retrieve(
        "AAPL revenue",
        namespaces=["sec_filings", "tenant:a:123"],
        top_k=5,
    )
    assert len(results) == 3
    # Shared doc appearing in BOTH dense and FTS rankings must win RRF!
    assert results[0].page_content == doc_shared.page_content
    assert results[0].metadata["rrf_score"] > results[1].metadata["rrf_score"]


def test_extract_fts_filters_handles_nested_and_dicts():
    from finsight.db import _extract_fts_filters

    ticker, fy, doc_type = _extract_fts_filters(
        {"$and": [{"ticker": "aapl"}, {"fiscal_year": "2025"}, {"type": "sec_filing"}]}
    )
    assert (ticker, fy, doc_type) == ("AAPL", "2025", "sec_filing")
    assert _extract_fts_filters(None) == (None, None, None)


def test_ingest_documents_mirrors_fts_and_tolerates_db_failure(monkeypatch):
    mirrored: list[tuple[str, int]] = []

    class FakeStore:
        def add_documents(self, batch, ids=None):
            return None

    import finsight.db as db_mod

    monkeypatch.setattr(vector_store, "get_vector_store", lambda ns: FakeStore())
    monkeypatch.setattr(vector_store.query_cache, "bump_scope_revision", lambda ns: None)
    monkeypatch.setattr(
        db_mod,
        "register_document_chunks_sync",
        lambda *, namespace, documents, version: mirrored.append((namespace, len(documents))) or len(documents),
    )

    docs = [Document(page_content="Apple revenue $391B", metadata={"source_id": "aapl", "chunk_index": 0})]
    assert vector_store.ingest_documents(docs, namespace="sec_filings", mirror_fts=True) == 1
    assert mirrored == [("sec_filings", 1)]

    def _boom(**kwargs):
        raise RuntimeError("postgres down")

    monkeypatch.setattr(db_mod, "register_document_chunks_sync", _boom)
    assert vector_store.ingest_documents(docs, namespace="sec_filings", mirror_fts=True) == 1


def test_is_boilerplate_sec_chunk_filters_cover_and_toc_only():
    from finsight.ingestion.document_processor import is_boilerplate_sec_chunk

    cover = "| Title of each class | Trading Symbol(s) | Name of each exchange on which registered |\n| --- | --- | --- |\n| 0.500% Notes due 2031 | AAPL | Nasdaq |"
    toc = "| Item 1. | Business | 4 |\n| Item 1A. | Risk Factors | 12 |\n| Item 7. | MD&A | 25 |"
    real_table = "| Debt Instrument | Maturity | Principal |\n| --- | --- | --- |\n| Senior Notes due 2031 | 2031 | $1,500 million |"
    assert is_boilerplate_sec_chunk(cover) is True
    assert is_boilerplate_sec_chunk(toc) is True
    assert is_boilerplate_sec_chunk(real_table) is False

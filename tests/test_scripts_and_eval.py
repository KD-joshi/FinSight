"""Tests for CLI scripts, ingestion namespace passing, and evaluation fixes."""

from __future__ import annotations

from langchain_core.documents import Document
from scripts import reingest_session

from finsight.evaluation import evaluator, generate_dataset, langsmith_eval
from finsight.ingestion import ingest


def test_reingest_extract_urls_preserves_paths_and_queries():
    text = (
        "Check https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm "
        "and (https://example.com/report.pdf?year=2025&lang=en)."
    )
    urls = reingest_session.extract_urls(text)
    assert urls == [
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm",
        "https://example.com/report.pdf?year=2025&lang=en",
    ]


def test_ingest_passes_explicit_namespace(monkeypatch):
    captured: dict = {}
    sample_doc = Document(page_content="hello", metadata={"ticker": "AAPL"})

    monkeypatch.setattr(ingest, "process_all_tickers", lambda **kw: [sample_doc])
    monkeypatch.setattr(
        ingest,
        "ingest_documents",
        lambda docs, namespace, version="v1": captured.update(
            {"count": len(docs), "namespace": namespace, "version": version}
        ) or len(docs),
    )

    count = ingest.run_ingestion(tickers=["AAPL"], namespace="sec_filings")
    assert count == 1
    assert captured == {"count": 1, "namespace": "sec_filings", "version": "v1"}


def test_generate_dataset_uses_list_and_fetch_instead_of_zero_vector(monkeypatch):
    class FakeIndex:
        def __init__(self):
            self.queried = False

        def query(self, **kwargs):
            self.queried = True
            raise AssertionError("Should not call index.query with zero vector!")

        def list(self, namespace, limit):
            yield ["vec-1", "vec-2"]

        def fetch(self, ids, namespace):
            assert ids == ["vec-1", "vec-2"]
            assert namespace == "sec_filings"
            return {
                "vectors": {
                    "vec-1": {"metadata": {"text": "A" * 400, "ticker": "AAPL"}},
                    "vec-2": {"metadata": {"text": "too short"}},
                }
            }

    fake = FakeIndex()
    docs = generate_dataset.fetch_sample_documents(limit=10, namespace="sec_filings", index=fake)
    assert fake.queried is False
    assert len(docs) == 1
    assert docs[0].metadata["vector_id"] == "vec-1"


def test_langsmith_eval_uses_unique_thread_id_per_example(monkeypatch):
    seen_threads: list[str] = []

    class FakeAgent:
        def invoke(self, state, config):
            seen_threads.append(config["configurable"]["thread_id"])
            assert state["session_id"] == "sec_filings"
            return {"generation": "answer", "documents": [], "route": "simple"}

    monkeypatch.setattr(langsmith_eval, "get_rag_agent", lambda: FakeAgent())
    out1 = langsmith_eval.predict({"question": "Q1"}, namespace="sec_filings")
    out2 = langsmith_eval.predict({"question": "Q2"}, namespace="sec_filings")
    assert out1["thread_id"] != out2["thread_id"]
    assert len(set(seen_threads)) == 2


def test_build_judge_llm_excludes_primary_groq(monkeypatch):
    from langchain_core.messages import AIMessage
    from langchain_core.prompt_values import StringPromptValue

    called: list[str] = []

    class FakeLLM:
        def __init__(self, name: str):
            self.name = name

        def invoke(self, prompt: str, **kwargs):
            return AIMessage(
                content=[{"type": "reasoning", "reasoning": "hidden"}, {"type": "text", "text": f"ok from {self.name}"}],
                response_metadata={"finish_reason": "COMPLETE"},
            )

    monkeypatch.setattr(evaluator, "get_fallback_llm", lambda **kw: called.append("gemini") or FakeLLM("gemini"))
    monkeypatch.setattr(evaluator, "get_cohere_llm", lambda **kw: called.append("cohere") or FakeLLM("cohere"))

    llm, label = evaluator.build_judge_llm("cohere")
    assert label == "cohere->gemini"
    assert isinstance(llm, evaluator.CleanJudgeLLM)
    assert called == ["cohere", "gemini"]

    result = llm.generate_text(StringPromptValue(text="hi"))
    assert result.generations[0][0].text == "ok from cohere"
    assert llm.is_finished(result) is True


def test_load_eval_rows_jsonl_filters_references(tmp_path):
    ds = tmp_path / "golden.jsonl"
    ds.write_text(
        '{"id":"1","category":"sec","question":"Q1","reference":"Ref 1"}\n'
        '{"id":"2","category":"sec","question":"Q2","reference":""}\n',
        encoding="utf-8",
    )
    all_rows = evaluator.load_eval_rows(ds)
    ref_rows = evaluator.load_eval_rows(ds, require_reference=True)
    assert len(all_rows) == 2
    assert len(ref_rows) == 1
    assert ref_rows[0]["id"] == "1"

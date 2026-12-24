"""Tests for all Phase 1 LangGraph P0 bug fixes."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

from finsight.agents import graph as g
from finsight.rag import chains


def test_should_bypass_cache_does_not_flag_accounting_terms():
    assert g.should_bypass_cache("What is Apple's current ratio?") is False
    assert g.should_bypass_cache("List Tesla's current liabilities in 2024") is False
    assert g.should_bypass_cache("Compare AAPL and MSFT gross margin") is False

    assert g.should_bypass_cache("Search the web for Nvidia news") is True
    assert g.should_bypass_cache("What is the latest AAPL earnings release?") is True
    assert g.should_bypass_cache("What is Apple's current stock price?") is True
    assert g.should_bypass_cache("Check Tesla market updates today") is True


def test_build_and_merge_retrieval_filters_preserve_all_companies():
    f_aapl = g.build_retrieval_filters({
        "company_name": "Apple",
        "ticker": None,
        "fiscal_year": "2024",
        "type": None,
    })
    f_tsla = g.build_retrieval_filters({
        "company_name": "Tesla",
        "ticker": "TSLA",
        "fiscal_year": "2024",
        "type": None,
    })
    assert "AAPL" in str(f_aapl)
    assert "2024" in str(f_aapl)

    merged = g.merge_retrieval_filters([f_aapl, f_tsla])
    assert "$or" in merged
    assert "AAPL" in str(merged)
    assert "TSLA" in str(merged)


def test_prompt_fingerprint_changes_when_non_generator_prompt_changes(monkeypatch):
    fp1 = g.compute_prompt_fingerprint()
    monkeypatch.setattr(chains, "ROUTER_SYSTEM_PROMPT", chains.ROUTER_SYSTEM_PROMPT + " tweak")
    fp2 = g.compute_prompt_fingerprint()
    assert fp1 != fp2


def test_generate_and_verify_do_not_pollute_chat_history_on_reject(monkeypatch):
    captured_grader_inputs: list[dict] = []

    def fake_grader(inputs):
        captured_grader_inputs.append(inputs)
        return {"score": "no", "supported": False, "answers_question": True, "reasoning": "Bad claim"}

    docs = [Document(page_content="Apple net sales were $391B in FY2024.", metadata={"source": "10-K"})]
    base_state = {
        "question": "What was Apple's FY2024 revenue?",
        "documents": docs,
        "chat_history": [HumanMessage(content="What was Apple's FY2024 revenue?")],
        "retry_count": 0,
        "max_retries": 2,
    }

    # Stage 1: fabricated number ($999B) is rejected deterministically before calling LLM grader.
    gen_bad_num = g._make_generate(RunnableLambda(lambda _: "Apple revenue was $999B."))
    verify_node = g._make_verify_answer(RunnableLambda(fake_grader))
    gen_out = gen_bad_num(base_state)
    assert "draft_generation" in gen_out
    assert "chat_history" not in gen_out
    assert "generation" not in gen_out

    ver_out = verify_node({**base_state, **gen_out})
    assert ver_out["verification_passed"] is False
    assert "$999B" in ver_out["verification_reason"]
    assert captured_grader_inputs == []
    assert g._route_after_verification({**base_state, **gen_out, **ver_out}) == "rewrite_query"

    # Stage 2: when numeric check passes, LLM grader receives retrieved context and can still reject.
    gen_ok_num = g._make_generate(RunnableLambda(lambda _: "Apple sold a rocket with $391B revenue [C1]."))
    gen_out2 = gen_ok_num(base_state)
    ver_out2 = verify_node({**base_state, **gen_out2})
    assert ver_out2["verification_passed"] is False
    assert "391B" in captured_grader_inputs[0]["context"]


def test_finalize_answer_commits_history_and_caches(monkeypatch):
    writes: list[tuple] = []
    monkeypatch.setattr(g.query_cache, "set", lambda *args, **kwargs: writes.append((args, kwargs)))

    finalize_node = g._make_finalize_answer(prompt_fingerprint="p", model_fingerprint="m")
    docs = [Document(page_content="Revenue was $391B.", metadata={"source": "10-K"})]
    out = finalize_node({
        "question": "Apple revenue?",
        "draft_generation": "Apple's revenue was $391B.",
        "verification_passed": True,
        "documents": docs,
        "session_id": "s1",
        "cache_revision": 0,
    })
    assert out["generation"] == "Apple's revenue was $391B."
    assert len(out["chat_history"]) == 1
    assert out["chat_history"][0].content == "Apple's revenue was $391B."
    assert len(writes) == 1


def test_complex_retrieve_retries_use_current_query():
    seen_queries: list[str] = []

    class FakeRetriever:
        def retrieve(self, query, **kwargs):
            seen_queries.append(query)
            return [Document(page_content=f"Result for {query}", metadata={"source": "doc"})]

    analyzer = RunnableLambda(lambda _: {"company_name": None, "ticker": None, "fiscal_year": None, "type": None})
    retrieve_node = g._make_retrieve(FakeRetriever(), analyzer)

    # First complex pass uses sub_queries
    out1 = retrieve_node({
        "route": "complex",
        "question": "Compare AAPL and TSLA",
        "sub_queries": ["AAPL revenue", "TSLA revenue"],
        "current_query": "AAPL revenue",
        "retry_count": 0,
        "web_search_attempted": False,
        "session_id": "sec_filings",
    })
    assert seen_queries == ["AAPL revenue", "TSLA revenue"]
    assert {d.metadata["_sub_query"] for d in out1["documents"]} == {"AAPL revenue", "TSLA revenue"}

    # Retry pass must use rewritten current_query, NOT stale sub_queries
    seen_queries.clear()
    retrieve_node({
        "route": "complex",
        "question": "Compare AAPL and TSLA",
        "sub_queries": ["AAPL revenue", "TSLA revenue"],
        "current_query": "Rewritten combined revenue query",
        "retry_count": 1,
        "web_search_attempted": False,
        "session_id": "sec_filings",
    })
    assert seen_queries == ["Rewritten combined revenue query"]


def test_complex_rerank_preserves_secondary_entity_chunks(monkeypatch):
    class FakeRanker:
        def rerank(self, request):
            q = request.query.lower()
            ranked = []
            for p in request.passages:
                text = p["text"].lower()
                score = 0.9 if ("aapl" in q and "apple" in text) or ("tsla" in q and "tesla" in text) else 0.01
                ranked.append({"id": p["id"], "score": score})
            ranked.sort(key=lambda item: item["score"], reverse=True)
            return ranked

    rerank_node = g._make_rerank_documents(ranker=FakeRanker())
    docs = [
        Document(page_content="Apple revenue was $391B", metadata={"_sub_query": "AAPL revenue", "ticker": "AAPL"}),
        Document(page_content="Tesla revenue was $97B", metadata={"_sub_query": "TSLA revenue", "ticker": "TSLA"}),
    ]
    out = rerank_node({
        "question": "Compare AAPL and TSLA",
        "current_query": "AAPL revenue",
        "documents": docs,
        "active_filters": {},
    })
    tickers = {d.metadata["ticker"] for d in out["documents"]}
    assert tickers == {"AAPL", "TSLA"}
    assert all("_sub_query" not in d.metadata for d in out["documents"])


def test_surf_and_ingest_node_uses_injected_analyzer(monkeypatch):
    calls: list[dict] = []

    def fake_surf(query, namespace, extra_metadata):
        calls.append({"query": query, "namespace": namespace, "extra_metadata": extra_metadata})
        return [Document(page_content="web", metadata={})]

    import finsight.tools.web_surfer as ws

    monkeypatch.setattr(ws, "surf_and_ingest", fake_surf)
    monkeypatch.setattr(g.query_cache, "get_scope_revision", lambda _: 2)

    analyzer = RunnableLambda(lambda _: {
        "company_name": "Apple",
        "ticker": None,
        "fiscal_year": "2024",
        "type": None,
        "optimized_search_query": "Apple FY2024 revenue",
    })
    node = g._make_surf_and_ingest_node(analyzer)
    out = node({"question": "What was Apple revenue in 2024?", "session_id": "s1"})

    assert calls == [{
        "query": "Apple FY2024 revenue",
        "namespace": "s1",
        "extra_metadata": {"company_name": "Apple", "ticker": "AAPL"},
    }]
    assert out["web_search_attempted"] is True
    assert out["cache_revision"] == 2


def test_route_query_preserves_web_flag_and_honors_eval_config(monkeypatch):
    lookups: list[bool] = []
    monkeypatch.setattr(
        g.query_cache,
        "lookup",
        lambda *args, **kwargs: (lookups.append(bool(kwargs.get("bypass"))), (0, None))[1],
    )
    router = RunnableLambda(lambda _: {"complexity": "explicit_web_search", "reasoning": "web"})
    node = g._make_route_query(router)

    out_disabled = node(
        {"question": "Search the web for Nvidia earnings", "session_id": "s1"},
        config={"configurable": {"disable_web_search": True, "disable_cache": True}},
    )
    assert lookups == [True]
    assert out_disabled["route"] == "simple"
    assert out_disabled["web_search_attempted"] is True
    assert out_disabled["web_search_used"] is False

    router_simple = RunnableLambda(lambda _: {"complexity": "simple", "reasoning": "lookup"})
    node_simple = g._make_route_query(router_simple)
    out_preserved = node_simple(
        {"question": "Apple FY2024 revenue", "session_id": "s1", "web_search_attempted": True},
    )
    assert out_preserved["web_search_attempted"] is True


def test_ask_human_consent_preserves_semantic_route(monkeypatch):
    approved = g.ask_human_consent(
        {"route": "complex", "question": "Compare AAPL and MSFT"},
        config={"configurable": {"skip_human_consent": True}},
    )
    assert "route" not in approved
    assert approved["human_consent"] is True
    assert approved["web_search_used"] is True
    assert g._should_surf_or_end({**approved, "route": "complex"}) == "surf_and_ingest_node"

    disabled = g.ask_human_consent(
        {"route": "simple", "question": "Apple revenue"},
        config={"configurable": {"disable_web_search": True, "skip_human_consent": True}},
    )
    assert "route" not in disabled
    assert disabled["human_consent"] is False
    assert disabled["web_search_attempted"] is True
    assert g._should_surf_or_end({**disabled, "route": "simple"}) == "END"

    monkeypatch.setattr("langgraph.types.interrupt", lambda msg: False)
    cancelled = g.ask_human_consent(
        {"route": "complex", "question": "Compare AAPL and MSFT"},
        config={"configurable": {}},
    )
    assert "route" not in cancelled
    assert cancelled["consent_cancelled"] is True
    assert g._should_surf_or_end({**cancelled, "route": "complex"}) == "END"


def test_generate_normalizes_citations_and_finalize_respects_disable_cache(monkeypatch):
    writes: list[tuple] = []
    monkeypatch.setattr(g.query_cache, "set", lambda *args, **kwargs: writes.append((args, kwargs)))

    docs = [Document(page_content="Apple revenue was $391B in FY2024.", metadata={"source": "10-K"})]
    gen_node = g._make_generate(RunnableLambda(lambda _: "Apple earned $391B【C1†L1-L2】."))
    gen_out = gen_node({"question": "Apple revenue?", "documents": docs})
    assert gen_out["draft_generation"] == "Apple earned $391B[C1]."

    finalize_node = g._make_finalize_answer()
    finalize_node(
        {
            "question": "Apple revenue?",
            "draft_generation": "Apple earned $391B【C1】.",
            "verification_passed": True,
            "documents": docs,
            "session_id": "s1",
            "cache_revision": 0,
        },
        config={"configurable": {"disable_cache": True}},
    )
    assert writes == []


def test_filter_scored_group_applies_relative_cutoff_and_upload_floor():
    d_top = Document(page_content="Strong match", metadata={"type": "sec_filing"})
    d_mid = Document(page_content="Decent match", metadata={"type": "sec_filing"})
    d_tail = Document(page_content="Weak tail", metadata={"type": "sec_filing"})
    d_upload = Document(page_content="User PDF", metadata={"type": "user_upload"})

    kept = g._filter_scored_group(
        [(d_top, 0.90), (d_mid, 0.40), (d_tail, 0.20), (d_upload, 0.08)],
        threshold=0.10,
        relative_cutoff=0.35,  # effective floor = max(0.10, 0.315) = 0.315
        is_upload_query=True,
        upload_floor=0.05,
    )
    assert [d.page_content for d, _ in kept] == ["Strong match", "Decent match", "User PDF"]

    # Non-upload query drops both weak tail and low-score upload.
    kept_std = g._filter_scored_group(
        [(d_top, 0.90), (d_mid, 0.40), (d_tail, 0.20), (d_upload, 0.08)],
        threshold=0.10,
        relative_cutoff=0.35,
        is_upload_query=False,
    )
    assert [d.page_content for d, _ in kept_std] == ["Strong match", "Decent match"]


def test_generate_attaches_deterministic_calculator_citation():
    docs = [Document(page_content="DCF terminal value equals FCF / (WACC - g).", metadata={"source": "guide"})]
    gen_node = g._make_generate(
        RunnableLambda(lambda inp: "Denominator falls from 6% to 5%, raising terminal value by 20% [C2].")
    )
    out = gen_node({
        "question": "With a WACC of 9%, how does increasing the perpetual growth rate (g) from 3% to 4% affect TV?",
        "documents": docs,
    })
    assert len(out["documents"]) == 2
    assert out["citations"][1]["citation_id"] == "C2"
    assert out["citations"][1]["source"] == "calculator:ast"

    verify_node = g._make_verify_answer(
        RunnableLambda(lambda _: {"score": "yes", "supported": True, "answers_question": True, "reasoning": "ok"})
    )
    ver_out = verify_node({"question": "DCF?", "draft_generation": out["draft_generation"], "documents": out["documents"], "citations": out["citations"]})
    assert ver_out["verification_passed"] is True

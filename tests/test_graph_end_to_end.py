"""Mocked end-to-end integration tests for the full parallel LangGraph agent."""

from __future__ import annotations

import uuid

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from finsight.agents import graph as g
from finsight.tools.market_data import MarketSnapshot
from finsight.utils.query_cache import QueryCache


class _FakeRanker:
    def rerank(self, request):
        q = request.query.lower()
        out = []
        for p in request.passages:
            text = p["text"].lower()
            score = 0.95 if ("aapl" in q and "apple" in text) or ("tsla" in q and "tesla" in text) else 0.85
            out.append({"id": p["id"], "score": score})
        return sorted(out, key=lambda x: x["score"], reverse=True)


def _wire_fake_agent(
    monkeypatch,
    tmp_path,
    *,
    router_fn,
    planner_fn=None,
    analyzer_fn=None,
    generator_fn,
    grader_fn=None,
    retriever_fn,
    market_snapshot_fn=None,
    max_retries=1,
):
    cache = QueryCache(cache_file=tmp_path / "test_cache.sqlite")
    monkeypatch.setattr(g, "query_cache", cache)

    monkeypatch.setattr(g, "build_router_chain", lambda _: RunnableLambda(router_fn))
    monkeypatch.setattr(g, "build_planner_chain", lambda _: RunnableLambda(planner_fn or (lambda x: {"sub_queries": [x["question"]]})))
    monkeypatch.setattr(g, "build_query_analyzer_chain", lambda _: RunnableLambda(analyzer_fn or (lambda _: {"company_name": None, "ticker": None, "fiscal_year": None, "type": None})))
    monkeypatch.setattr(g, "build_rewriter_chain", lambda _: RunnableLambda(lambda x: x["question"] + " detailed"))
    monkeypatch.setattr(g, "build_generator_chain", lambda _: RunnableLambda(generator_fn))
    monkeypatch.setattr(g, "build_condense_question_chain", lambda _: RunnableLambda(lambda x: x["question"]))
    monkeypatch.setattr(g, "build_conversational_chain", lambda _: RunnableLambda(lambda _: "Hi, I am FinSight."))
    monkeypatch.setattr(
        g,
        "build_answer_grader_chain",
        lambda _: RunnableLambda(
            grader_fn or (lambda _: {"score": "yes", "supported": True, "answers_question": True, "reasoning": "ok"})
        ),
    )

    class FakeRetriever:
        def retrieve(self, query, **kwargs):
            return retriever_fn(query, **kwargs)

    dummy_llm = RunnableLambda(lambda _: "ok")
    return g.build_rag_agent(
        retriever=FakeRetriever(),
        llm=dummy_llm,
        small_llm=dummy_llm,
        max_retries=max_retries,
        checkpointer=InMemorySaver(),
        ranker=_FakeRanker(),
        market_snapshot_fn=market_snapshot_fn,
    )


def test_simple_route_and_cache_hit(monkeypatch, tmp_path):
    doc = Document(page_content="Apple FY2024 net sales were $391.035 billion.", metadata={"ticker": "AAPL", "source": "aapl_10k"})
    agent = _wire_fake_agent(
        monkeypatch,
        tmp_path,
        router_fn=lambda _: {"complexity": "simple", "reasoning": "single lookup"},
        generator_fn=lambda _: "Apple net sales were $391.035 billion in FY2024 [C1].",
        retriever_fn=lambda q, **kw: [doc],
    )
    tid = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": tid}}
    res1 = agent.invoke(
        {"question": "Apple FY2024 revenue?", "session_id": f"tenant:a:{tid}", "chat_history": [HumanMessage(content="Apple FY2024 revenue?")]},
        config=cfg,
    )
    assert res1["route"] == "simple"
    assert res1["citations"][0]["citation_id"] == "C1"
    assert len(res1["chat_history"]) == 2  # Human + committed AI

    # Second identical call hits cache and returns citations + cached_at
    res2 = agent.invoke(
        {"question": "Apple FY2024 revenue?", "session_id": f"tenant:a:{tid}", "chat_history": [HumanMessage(content="Apple FY2024 revenue?")]},
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )
    assert res2["route"] == "cached"
    assert res2["cached_at"] is not None
    assert res2["citations"][0]["citation_id"] == "C1"


def test_complex_parallel_send_merges_both_companies(monkeypatch, tmp_path):
    def fake_retrieve(query, **kwargs):
        if "AAPL" in query:
            return [Document(page_content="Apple FY2024 revenue was $391.035 billion.", metadata={"ticker": "AAPL", "source": "aapl_10k"})]
        return [Document(page_content="Tesla FY2024 revenue was $97.69 billion.", metadata={"ticker": "TSLA", "source": "tsla_10k"})]

    agent = _wire_fake_agent(
        monkeypatch,
        tmp_path,
        router_fn=lambda _: {"complexity": "complex", "reasoning": "comparison"},
        planner_fn=lambda _: {"sub_queries": ["AAPL FY2024 revenue", "TSLA FY2024 revenue"]},
        generator_fn=lambda _: "Apple earned $391.035 billion [C1] while Tesla earned $97.69 billion [C2].",
        retriever_fn=fake_retrieve,
    )
    tid = str(uuid.uuid4())
    res = agent.invoke(
        {"question": "Compare AAPL and TSLA FY2024 revenue", "session_id": f"tenant:a:{tid}", "chat_history": [HumanMessage(content="Compare AAPL and TSLA FY2024 revenue")]},
        config={"configurable": {"thread_id": tid}},
    )
    tickers = {c["ticker"] for c in res["citations"]}
    assert tickers == {"AAPL", "TSLA"}
    assert res["verification_passed"] is True


def test_numeric_mismatch_rejects_and_retries_without_polluting_history(monkeypatch, tmp_path):
    attempts = 0

    def fake_gen(inputs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return "Apple revenue was $999 billion [C1]."
        return "Apple revenue was $391.035 billion [C1]."

    doc = Document(page_content="Apple FY2024 revenue was $391.035 billion.", metadata={"ticker": "AAPL", "source": "aapl_10k"})
    agent = _wire_fake_agent(
        monkeypatch,
        tmp_path,
        router_fn=lambda _: {"complexity": "simple", "reasoning": "lookup"},
        generator_fn=fake_gen,
        retriever_fn=lambda q, **kw: [doc],
        max_retries=2,
    )
    tid = str(uuid.uuid4())
    res = agent.invoke(
        {"question": "Apple revenue?", "session_id": f"tenant:a:{tid}", "chat_history": [HumanMessage(content="Apple revenue?")]},
        config={"configurable": {"thread_id": tid}},
    )
    assert attempts == 2
    assert "391.035" in res["generation"]
    ai_messages = [m for m in res["chat_history"] if m.type == "ai"]
    assert len(ai_messages) == 1
    assert "999" not in ai_messages[0].content


def test_market_data_fast_path(monkeypatch, tmp_path):
    snap = MarketSnapshot(
        ticker="AAPL",
        company_name="Apple Inc.",
        currency="USD",
        price=225.5,
        previous_close=220.0,
        day_change_pct=2.5,
        fetched_at="2026-12-23T12:00:00+00:00",
    )
    agent = _wire_fake_agent(
        monkeypatch,
        tmp_path,
        router_fn=lambda _: {"complexity": "simple", "reasoning": "quote"},
        analyzer_fn=lambda _: {"company_name": "Apple", "ticker": "AAPL", "fiscal_year": None, "type": None},
        generator_fn=lambda _: "Apple's current stock price is $225.5 [C1].",
        retriever_fn=lambda q, **kw: [],
        market_snapshot_fn=lambda ticker: snap,
    )
    tid = str(uuid.uuid4())
    res = agent.invoke(
        {"question": "What is Apple's current stock price?", "session_id": f"tenant:a:{tid}", "chat_history": [HumanMessage(content="What is Apple's current stock price?")]},
        config={"configurable": {"thread_id": tid}},
    )
    assert res["route"] == "market_data"
    assert res["citations"][0]["source"] == "yfinance:AAPL"
    assert "225.5" in res["generation"]


def test_hitl_interrupt_and_cancel_resume(monkeypatch, tmp_path):
    agent = _wire_fake_agent(
        monkeypatch,
        tmp_path,
        router_fn=lambda _: {"complexity": "simple", "reasoning": "lookup"},
        generator_fn=lambda _: "unused",
        retriever_fn=lambda q, **kw: [],
        max_retries=0,
    )
    tid = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": tid}}
    agent.invoke(
        {"question": "Obscure private company memo?", "session_id": f"tenant:a:{tid}", "max_retries": 0, "chat_history": [HumanMessage(content="Obscure private company memo?")]},
        config=cfg,
    )
    paused = agent.get_state(cfg)
    assert paused.next

    resumed = agent.invoke(Command(resume=False), config=cfg)
    assert resumed["generation"] == "Search cancelled by user."
    assert any(m.content == "Search cancelled by user." for m in resumed["chat_history"])

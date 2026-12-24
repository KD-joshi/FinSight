"""Tests for RAG chains, prompts, dynamic years, and Pydantic schemas."""

from __future__ import annotations

import re

from langchain_core.runnables import RunnableLambda

from finsight.rag import chains


def _dummy_llm(payload: str = "ok"):
    return RunnableLambda(lambda _: payload)


def test_build_all_chains_succeeds_without_name_error():
    built = chains.build_all_chains(_dummy_llm())
    expected = {
        "rewriter",
        "generator",
        "router",
        "planner",
        "analyzer",
        "condenser",
        "conversational",
        "answer_grader",
    }
    assert set(built.keys()) == expected


def test_generator_prompt_has_unique_rule_numbers():
    prompt = chains._generator_system_prompt()
    numbers = [int(n) for n in re.findall(r"^(\d+)\.\s+\*\*", prompt, flags=re.MULTILINE)]
    assert numbers == list(range(1, len(numbers) + 1))


def test_planner_prompt_uses_dynamic_year(monkeypatch):
    monkeypatch.setattr(chains, "_current_year", lambda: 2028)
    prompt = chains._planner_system_prompt()
    assert "2028" in prompt
    assert "2027" in prompt
    assert "2023" not in prompt
    assert "2024" not in prompt


def test_answer_grader_requires_context_placeholder():
    assert "{context}" in chains.ANSWER_GRADER_USER_PROMPT
    assert "{question}" in chains.ANSWER_GRADER_USER_PROMPT
    assert "{generation}" in chains.ANSWER_GRADER_USER_PROMPT


def test_structured_chain_validates_with_pydantic_via_json_fallback():
    llm = RunnableLambda(
        lambda _: '{"score": "no", "supported": false, "answers_question": true, "reasoning": "Mismatch"}'
    )
    chain = chains.build_answer_grader_chain(llm)
    out = chain.invoke({"question": "Q", "context": "Revenue was $10B", "generation": "Revenue was $99B"})
    assert out == {
        "score": "no",
        "supported": False,
        "answers_question": True,
        "reasoning": "Mismatch",
    }


def test_wrap_model_structured_prefers_json_mode_with_fallback():
    seen: list[tuple] = []

    class JsonModeModel:
        def with_structured_output(self, schema, method=None):
            seen.append((schema.__name__, method))
            return "wrapped"

    class LegacyModel:
        def with_structured_output(self, schema):
            seen.append((schema.__name__, "default"))
            return "legacy"

    assert chains._wrap_model_structured(JsonModeModel(), chains.RouterOutput) == "wrapped"
    assert chains._wrap_model_structured(LegacyModel(), chains.RouterOutput) == "legacy"
    assert seen == [("RouterOutput", "json_mode"), ("RouterOutput", "default")]

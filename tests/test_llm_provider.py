"""Tests for LLM provider factory parameter forwarding and fallback selection."""

from __future__ import annotations

import pytest

from finsight.utils import llm_provider


class _FakeModel:
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs
        self.fallbacks = []

    def with_fallbacks(self, others):
        self.fallbacks = list(others)
        return self


def test_get_fallback_llm_forwards_temperature(monkeypatch):
    monkeypatch.setattr(llm_provider.settings, "google_api_key", "goog-key")
    monkeypatch.setattr(llm_provider.settings, "gemini_thinking_level", None)
    monkeypatch.setattr(
        "langchain_google_genai.ChatGoogleGenerativeAI",
        lambda **kw: _FakeModel("gemini", **kw),
    )

    model = llm_provider.get_fallback_llm(temperature=0.35, max_tokens=512)
    assert model.kwargs["temperature"] == 0.35
    assert model.kwargs["max_output_tokens"] == 512
    assert "generation_config" not in model.kwargs


def test_get_cohere_llm_forwards_max_tokens(monkeypatch):
    monkeypatch.setattr(llm_provider.settings, "cohere_api_key", "coh-key")
    monkeypatch.setattr(
        llm_provider,
        "ChatCohere",
        lambda **kw: _FakeModel("cohere", **kw),
    )

    model = llm_provider.get_cohere_llm(temperature=0.2, max_tokens=777)
    assert model.kwargs["temperature"] == 0.2
    assert model.kwargs["max_tokens"] == 777


def test_get_llm_with_fallback_skips_missing_groq(monkeypatch):
    monkeypatch.setattr(llm_provider.settings, "groq_api_key", "")
    monkeypatch.setattr(llm_provider.settings, "google_api_key", "goog-key")
    monkeypatch.setattr(llm_provider.settings, "cohere_api_key", "coh-key")
    monkeypatch.setattr(
        "langchain_google_genai.ChatGoogleGenerativeAI",
        lambda **kw: _FakeModel("gemini", **kw),
    )
    monkeypatch.setattr(
        llm_provider,
        "ChatCohere",
        lambda **kw: _FakeModel("cohere", **kw),
    )

    model = llm_provider.get_llm_with_fallback(max_tokens=1024)
    assert model.name == "gemini"
    assert len(model.fallbacks) == 1
    assert model.fallbacks[0].name == "cohere"


def test_get_llm_with_fallback_raises_when_no_keys(monkeypatch):
    monkeypatch.setattr(llm_provider.settings, "groq_api_key", "")
    monkeypatch.setattr(llm_provider.settings, "google_api_key", "")
    monkeypatch.setattr(llm_provider.settings, "cohere_api_key", "")

    with pytest.raises(RuntimeError, match="No LLM providers"):
        llm_provider.get_llm_with_fallback()


def test_extract_text_content_strips_reasoning_blocks():
    cohere_blocks = [
        {"type": "reasoning", "id": "r1", "summary": [{"text": "internal thought"}]},
        {"type": "text", "text": "OK"},
    ]
    gemini_blocks = [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "Revenue was $391B.", "extras": {"signature": "sig"}},
    ]
    assert llm_provider.extract_text_content(cohere_blocks) == "OK"
    assert llm_provider.extract_text_content(gemini_blocks) == "Revenue was $391B."
    assert llm_provider.extract_text_content("plain text") == "plain text"


def test_use_small_model_selects_groq_fallback_model(monkeypatch):
    monkeypatch.setattr(llm_provider.settings, "groq_api_key", "g-key")
    monkeypatch.setattr(llm_provider.settings, "google_api_key", "")
    monkeypatch.setattr(llm_provider.settings, "cohere_api_key", "")
    monkeypatch.setattr(llm_provider.settings, "groq_fallback_model", "openai/gpt-oss-20b")
    monkeypatch.setattr(
        "langchain_groq.ChatGroq",
        lambda **kw: _FakeModel("groq", **kw),
    )

    model = llm_provider.get_llm_with_fallback(use_small_model=True, max_tokens=1024)
    assert model.kwargs["model"] == "openai/gpt-oss-20b"
    assert model.kwargs["max_tokens"] == 1024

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
        llm_provider,
        "ChatGoogleGenerativeAI",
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
        llm_provider,
        "ChatGoogleGenerativeAI",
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

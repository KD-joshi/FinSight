"""Pytest session fixtures to keep unit tests isolated and offline."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _disable_external_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from hitting LangSmith or live Postgres FTS."""
    from finsight.config import settings

    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    monkeypatch.setattr(settings, "fts_enabled", False)

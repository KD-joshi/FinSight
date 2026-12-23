"""Unit tests for the unified llama-cloud parsing helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from finsight.ingestion import llama_parser


class _FakeFiles:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def create(self, *, file, purpose: str):
        self.calls.append((getattr(file, "name", str(file)), purpose))
        return SimpleNamespace(id="file_123")


class _FakeParsing:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def test_parse_file_to_markdown_uses_markdown_full(tmp_path: Path):
    sample = tmp_path / "report.pdf"
    sample.write_bytes(b"%PDF-1.4 dummy")
    fake_files = _FakeFiles()
    fake_parsing = _FakeParsing(SimpleNamespace(markdown_full="# Revenue\n$100B", markdown=None, text_full=None))
    fake_client = SimpleNamespace(files=fake_files, parsing=fake_parsing)

    out = llama_parser.parse_file_to_markdown(sample, tier="cost_effective", client=fake_client)

    assert out == "# Revenue\n$100B"
    assert fake_files.calls == [(str(sample), "parse")]
    assert fake_parsing.kwargs["file_id"] == "file_123"
    assert fake_parsing.kwargs["tier"] == "cost_effective"
    assert fake_parsing.kwargs["expand"] == ["markdown", "markdown_full"]


def test_parse_file_to_markdown_joins_successful_pages(tmp_path: Path):
    sample = tmp_path / "report.pdf"
    sample.write_bytes(b"%PDF-1.4 dummy")
    pages = [
        SimpleNamespace(markdown="Page 1 content", success=True),
        SimpleNamespace(markdown="Broken", success=False),
        SimpleNamespace(markdown="Page 3 content", success=True),
    ]
    fake_client = SimpleNamespace(
        files=_FakeFiles(),
        parsing=_FakeParsing(SimpleNamespace(markdown_full=None, markdown=SimpleNamespace(pages=pages), text_full=None)),
    )

    out = llama_parser.parse_file_to_markdown(sample, client=fake_client)
    assert out == "Page 1 content\n\nPage 3 content"


def test_parse_file_to_markdown_requires_api_key(tmp_path: Path, monkeypatch):
    sample = tmp_path / "report.pdf"
    sample.write_bytes(b"%PDF-1.4 dummy")
    monkeypatch.setattr(llama_parser.settings, "llama_cloud_api_key", None)
    monkeypatch.setattr(llama_parser.settings, "llama_parse_api_key", None)

    with pytest.raises(RuntimeError, match="LLAMA_CLOUD_API_KEY"):
        llama_parser.parse_file_to_markdown(sample)

"""Tests for packaging, singletons, config alignment, and import hygiene."""

from __future__ import annotations

import importlib
from pathlib import Path


def test_settings_singleton_shared_between_canonical_and_shim():
    canonical = importlib.import_module("finsight.config")
    shim = importlib.import_module("config.settings")
    assert shim.settings is canonical.settings
    assert shim.Settings is canonical.Settings


def test_embedding_dimension_default_and_init_pinecone_alignment(monkeypatch):
    from finsight.config import Settings

    s = Settings(_env_file=None)
    assert s.embedding_dimension == 384
    assert s.embedding_model == "all-MiniLM-L6-v2"
    assert s.chunk_size <= 750
    assert s.default_corpus_namespace == "sec_filings"

    # Verify init_pinecone defaults to settings.embedding_dimension (384, not 768)
    import scripts.init_pinecone as init_pc

    captured: dict = {}

    class FakeIndexStatus:
        def __getitem__(self, key):
            return True

    class FakeDesc:
        status = FakeIndexStatus()

    class FakePinecone:
        def __init__(self, api_key):
            captured["api_key"] = api_key

        def list_indexes(self):
            return []

        def create_index(self, **kwargs):
            captured.update(kwargs)

        def describe_index(self, name):
            return FakeDesc()

    monkeypatch.setattr(init_pc, "Pinecone", FakePinecone)
    monkeypatch.setattr(init_pc.settings, "embedding_dimension", 384)
    monkeypatch.setattr(init_pc.settings, "pinecone_index_name", "finsight-test")
    init_pc.init_pinecone(api_key="pc-test-key")
    assert captured["dimension"] == 384
    assert captured["name"] == "finsight-test"


def test_no_src_finsight_imports_remain_in_code():
    root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for folder in ("src", "scripts", "config"):
        for path in (root / folder).rglob("*.py"):
            content = path.read_text(encoding="utf-8")
            if "src.finsight" in content:
                offenders.append(str(path.relative_to(root)))
    assert offenders == [], f"Found legacy src.finsight imports in: {offenders}"

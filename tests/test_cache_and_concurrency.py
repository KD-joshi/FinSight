"""Tests for RedisQueryCache revision semantics and thread-safe FlashRank reranking."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document

from finsight.agents import graph as g
from finsight.utils.query_cache import RedisQueryCache


class _FakePipeline:
    def __init__(self, store: dict[str, str]):
        self._store = store
        self._ops: list[tuple] = []

    def watch(self, key: str):
        return True

    def unwatch(self):
        self._ops.clear()

    def get(self, key: str):
        return self._store.get(key)

    def multi(self):
        self._ops.clear()

    def setex(self, key: str, ttl: int, value: str):
        self._ops.append((key, value))

    def execute(self):
        for k, v in self._ops:
            self._store[k] = v
        self._ops.clear()


class _FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    def get(self, key: str):
        return self.store.get(key)

    def incr(self, key: str):
        val = int(self.store.get(key, "0")) + 1
        self.store[key] = str(val)
        return val

    def delete(self, key: str):
        self.store.pop(key, None)

    def pipeline(self, transaction: bool = True):
        return _FakePipeline(self.store)


def test_redis_query_cache_revision_isolation():
    fake = _FakeRedis()
    cache = RedisQueryCache(client=fake, ttl_seconds=60)

    rev, hit = cache.lookup("Apple revenue?", scope_id="s1", prompt_fingerprint="p", model_fingerprint="m")
    assert rev == 0 and hit is None

    cache.set(
        "Apple revenue?",
        "$391B",
        [{"page_content": "Apple revenue $391B", "metadata": {}}],
        scope_id="s1",
        expected_revision=rev,
        prompt_fingerprint="p",
        model_fingerprint="m",
    )
    rev2, hit2 = cache.lookup("apple  revenue?", scope_id="s1", prompt_fingerprint="p", model_fingerprint="m")
    assert rev2 == 0 and hit2["answer"] == "$391B"

    # Bump revision invalidates prior answer and blocks stale writer
    cache.bump_scope_revision("s1")
    rev3, hit3 = cache.lookup("Apple revenue?", scope_id="s1", prompt_fingerprint="p", model_fingerprint="m")
    assert rev3 == 1 and hit3 is None

    cache.set(
        "Apple revenue?",
        "STALE",
        [{"page_content": "old", "metadata": {}}],
        scope_id="s1",
        expected_revision=0,
        prompt_fingerprint="p",
        model_fingerprint="m",
    )
    assert cache.lookup("Apple revenue?", scope_id="s1", prompt_fingerprint="p", model_fingerprint="m")[1] is None


def test_flashrank_rerank_is_serialized_across_20_concurrent_requests():
    active = 0
    max_active = 0
    guard = threading.Lock()

    class _StrictRanker:
        def rerank(self, request):
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            try:
                if active > 1:
                    raise RuntimeError("Concurrent ONNX access detected!")
                time.sleep(0.005)
                return [{"id": p["id"], "score": 0.9} for p in request.passages]
            finally:
                with guard:
                    active -= 1

    rerank_node = g._make_rerank_documents(ranker=_StrictRanker())
    docs = [Document(page_content="Apple revenue was $391B", metadata={"source": "10-K"})]

    def run_once(i: int):
        return rerank_node({"question": f"query {i}", "current_query": f"query {i}", "documents": docs, "active_filters": {}})

    with ThreadPoolExecutor(max_workers=20) as executor:
        results = list(executor.map(run_once, range(20)))

    assert max_active == 1
    assert all(len(r["documents"]) == 1 for r in results)

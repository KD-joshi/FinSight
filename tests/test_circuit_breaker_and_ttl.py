"""Tests for LLM circuit breakers, provider telemetry, and intent-based cache TTLs."""

from __future__ import annotations

from finsight.utils import llm_provider
from finsight.utils.query_cache import RedisQueryCache, ttl_for_route


def test_circuit_breaker_opens_and_recovers():
    now = 0.0
    breaker = llm_provider.ProviderCircuitBreaker(
        failure_threshold=2,
        cooldown_seconds=30.0,
        clock=lambda: now,
    )
    assert breaker.is_open("ChatGroq") is False
    breaker.record_failure("ChatGroq")
    assert breaker.is_open("ChatGroq") is False
    breaker.record_failure("ChatGroq")
    assert breaker.is_open("ChatGroq") is True

    # Half-open after cooldown
    now = 31.0
    assert breaker.is_open("ChatGroq") is False
    breaker.record_success("ChatGroq")
    assert breaker.is_open("ChatGroq") is False


def test_invoke_with_fallback_skips_open_circuit_and_returns_metadata(monkeypatch):
    class FailingGroq:
        def invoke(self, messages, **kwargs):
            raise AssertionError("Open-circuit provider should have been skipped!")

    class HealthyGemini:
        def invoke(self, messages, **kwargs):
            return [{"type": "text", "text": "Gemini OK"}]

    breaker = llm_provider.ProviderCircuitBreaker(failure_threshold=1, cooldown_seconds=60.0)
    breaker.record_failure("FailingGroq")

    monkeypatch.setattr(llm_provider, "_collect_providers", lambda **kw: [FailingGroq(), HealthyGemini()])
    text, meta = llm_provider.invoke_with_fallback(
        "hello",
        return_metadata=True,
        breaker=breaker,
    )
    assert text == "Gemini OK"
    assert meta["provider_used"] == "HealthyGemini"


def test_intent_based_cache_ttls_and_metadata():
    assert ttl_for_route("market_data") == 900
    assert ttl_for_route("simple", is_live_query=True) == 900
    assert ttl_for_route("explicit_web_search") == 86400
    assert ttl_for_route("simple") == 2592000

    ttls_seen: list[int] = []
    store: dict[str, str] = {}

    class _FakePipe:
        def __init__(self):
            self.ops = []

        def watch(self, k):
            return True

        def unwatch(self):
            self.ops.clear()

        def get(self, k):
            return store.get(k)

        def multi(self):
            self.ops.clear()

        def setex(self, k, ttl, v):
            ttls_seen.append(ttl)
            self.ops.append((k, v))

        def execute(self):
            for k, v in self.ops:
                store[k] = v

    class _FakeRedis:
        def get(self, k):
            return store.get(k)

        def delete(self, k):
            store.pop(k, None)

        def pipeline(self, transaction=True):
            return _FakePipe()

    cache = RedisQueryCache(client=_FakeRedis())
    cache.set(
        "AAPL quote?",
        "AAPL is $220 [C1].",
        [{"page_content": "Price: 220", "metadata": {}}],
        scope_id="s1",
        expected_revision=0,
        prompt_fingerprint="p",
        model_fingerprint="m",
        route="market_data",
        citations=[{"citation_id": "C1"}],
    )
    assert ttls_seen == [900]
    _, hit = cache.lookup("AAPL quote?", scope_id="s1", prompt_fingerprint="p", model_fingerprint="m")
    assert hit["route"] == "market_data"
    assert hit["citations"] == [{"citation_id": "C1"}]
    assert hit["created_at"] is not None

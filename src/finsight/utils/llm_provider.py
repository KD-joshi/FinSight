"""Unified LLM provider with timeouts, circuit breakers, and 3-tier fallback.

Strategy
--------
1. **Primary** — Groq Cloud (``openai/gpt-oss-120b``; ``openai/gpt-oss-20b`` for internal chains)
2. **Fallback 1** — Google Gemini 4 Helium (``gemini-4-helium``)
3. **Fallback 2** — Cohere Command A+ (``command-a-plus-05-2026``)

Includes ``extract_text_content`` for reasoning-capable content-block models
and ``ProviderCircuitBreaker`` to skip flapping providers during cooldowns.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from langchain_cohere import ChatCohere
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from finsight.config import settings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES: set[int] = {429, 500, 502, 503, 504}
_INITIAL_BACKOFF_SECS: float = 1.0
_BACKOFF_MULTIPLIER: float = 2.0
_REASONING_BLOCK_TYPES: set[str] = {"reasoning", "thinking", "redacted_thinking"}


class ProviderCircuitBreaker:
    """Thread-safe consecutive-failure circuit breaker per LLM provider."""

    def __init__(
        self,
        *,
        failure_threshold: int | None = None,
        cooldown_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = (
            failure_threshold
            if failure_threshold is not None
            else settings.circuit_breaker_failure_threshold
        )
        self._cooldown_seconds = (
            cooldown_seconds
            if cooldown_seconds is not None
            else settings.circuit_breaker_cooldown_seconds
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def is_open(self, provider: str) -> bool:
        with self._lock:
            opened = self._opened_at.get(provider)
            if opened is None:
                return False
            if self._clock() - opened >= self._cooldown_seconds:
                # Half-open: allow one probe attempt.
                self._opened_at.pop(provider, None)
                return False
            return True

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._failures.pop(provider, None)
            self._opened_at.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        with self._lock:
            count = self._failures.get(provider, 0) + 1
            self._failures[provider] = count
            if count >= self._failure_threshold:
                self._opened_at[provider] = self._clock()
                logger.warning(
                    "Circuit breaker opened for provider '%s' (%d consecutive failures; cooldown=%.0fs).",
                    provider,
                    count,
                    self._cooldown_seconds,
                )

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
            self._opened_at.clear()


circuit_breaker = ProviderCircuitBreaker()


def extract_text_content(value: Any) -> str:
    """Extract clean plain text from strings, ``BaseMessage``s, or content blocks."""
    content = value.content if isinstance(value, BaseMessage) else value

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                block_type = str(item.get("type", "")).lower()
                if block_type in _REASONING_BLOCK_TYPES:
                    continue
                if "text" in item and item["text"] is not None:
                    parts.append(str(item["text"]))
        return "".join(parts)
    if isinstance(content, dict):
        if str(content.get("type", "")).lower() in _REASONING_BLOCK_TYPES:
            return ""
        if "text" in content and content["text"] is not None:
            return str(content["text"])
    return str(content)


# ======================================================================
# Factory helpers
# ======================================================================

def get_llm(**kwargs: Any) -> BaseChatModel:
    """Return the primary Groq language model."""
    from langchain_groq import ChatGroq

    api_key = kwargs.pop("api_key", None)
    if not api_key and not settings.has_groq_key():
        raise ValueError("Groq API key not configured")

    model = kwargs.pop("model", None) or settings.groq_model
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    max_retries = kwargs.pop("max_retries", 0)
    timeout = kwargs.pop("timeout", settings.llm_timeout_seconds)

    return ChatGroq(
        model=model,
        api_key=api_key or settings.groq_api_key,
        temperature=temperature if temperature is not None else settings.llm_temperature,
        max_tokens=max_tokens if max_tokens is not None else settings.llm_max_tokens,
        max_retries=max_retries,
        timeout=timeout,
        **kwargs,
    )


def get_fallback_llm(**kwargs: Any) -> BaseChatModel:
    """Return the Google Gemini fallback model."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = kwargs.pop("google_api_key", None) or kwargs.pop("api_key", None)
    if not api_key and not settings.has_google_key():
        raise ValueError("Google API key not configured")

    model = kwargs.pop("model", None) or settings.gemini_model
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    max_retries = kwargs.pop("max_retries", 0)
    timeout = kwargs.pop("timeout", settings.llm_timeout_seconds)

    init_kwargs: dict[str, Any] = {
        "model": model,
        "google_api_key": api_key or settings.google_api_key,
        "temperature": temperature if temperature is not None else settings.llm_temperature,
        "max_output_tokens": max_tokens if max_tokens is not None else settings.llm_max_tokens,
        "max_retries": max_retries,
        "timeout": timeout,
        **kwargs,
    }
    if settings.gemini_thinking_level and "generation_config" not in init_kwargs:
        init_kwargs["generation_config"] = {
            "thinking_level": settings.gemini_thinking_level,
            "thinking_summaries": "auto",
        }

    return ChatGoogleGenerativeAI(**init_kwargs)


def get_cohere_llm(**kwargs: Any) -> BaseChatModel:
    """Return the Cohere fallback model."""
    api_key = kwargs.pop("cohere_api_key", None) or kwargs.pop("api_key", None)
    if not api_key and not settings.has_cohere_key():
        raise ValueError("Cohere API key not configured")

    model = kwargs.pop("model", None) or settings.cohere_model
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    max_retries = kwargs.pop("max_retries", 0)
    timeout = kwargs.pop("timeout", settings.llm_timeout_seconds)

    return ChatCohere(
        model=model,
        cohere_api_key=api_key or settings.cohere_api_key,
        temperature=temperature if temperature is not None else settings.llm_temperature,
        max_tokens=max_tokens if max_tokens is not None else settings.llm_max_tokens,
        max_retries=max_retries,
        timeout=timeout,
        **kwargs,
    )


def _collect_providers(*, use_small_model: bool = False, **kwargs: Any) -> list[BaseChatModel]:
    """Instantiate all configured LLM providers in priority order."""
    groq_kwargs = dict(kwargs)
    if use_small_model and "model" not in groq_kwargs:
        groq_kwargs["model"] = settings.groq_fallback_model

    factories: tuple[tuple[Callable[..., BaseChatModel], dict[str, Any]], ...] = (
        (get_llm, groq_kwargs),
        (get_fallback_llm, dict(kwargs)),
        (get_cohere_llm, dict(kwargs)),
    )
    providers: list[BaseChatModel] = []
    for factory, call_kwargs in factories:
        try:
            providers.append(factory(**call_kwargs))
        except ValueError:
            continue
    return providers


# ======================================================================
# Invocation with automatic waterfall fallback + circuit breaker
# ======================================================================

def _is_retryable(exc: Exception) -> bool:
    exc_str = str(exc).lower()
    status: int | None = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status is not None:
        try:
            if int(status) in _RETRYABLE_STATUS_CODES:
                return True
        except (TypeError, ValueError):
            pass
    retryable_substrings = (
        "429",
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "too many requests",
        "503",
        "unavailable",
        "timeout",
        "timed out",
    )
    return any(s in exc_str for s in retryable_substrings)


def invoke_with_fallback(
    prompt: str | list[BaseMessage] | ChatPromptTemplate,
    *,
    parse_to_str: bool = True,
    max_tokens: int | None = None,
    temperature: float | None = None,
    use_small_model: bool = False,
    return_metadata: bool = False,
    breaker: ProviderCircuitBreaker | None = None,
    **invoke_kwargs: Any,
) -> str | BaseMessage | tuple[str | BaseMessage, dict[str, Any]]:
    """Invoke the LLM with waterfall fallback and circuit-breaker skipping."""
    messages: list[BaseMessage]
    if isinstance(prompt, str):
        messages = [HumanMessage(content=prompt)]
    elif isinstance(prompt, ChatPromptTemplate):
        messages = prompt.format_messages(**invoke_kwargs)
        invoke_kwargs = {}
    else:
        messages = list(prompt)

    provider_kwargs: dict[str, Any] = {}
    if max_tokens is not None:
        provider_kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        provider_kwargs["temperature"] = temperature

    providers = _collect_providers(use_small_model=use_small_model, **provider_kwargs)
    if not providers:
        raise RuntimeError("No LLM providers are configured in settings!")

    active_breaker = breaker if breaker is not None else circuit_breaker
    healthy = [p for p in providers if not active_breaker.is_open(type(p).__name__)]
    candidates = healthy or providers  # Probe all if every circuit is currently open.

    last_exc: Exception | None = None
    max_retries = settings.llm_max_retries

    for i, provider in enumerate(candidates):
        provider_name = type(provider).__name__
        max_attempts = max_retries if i == 0 else 1
        backoff = _INITIAL_BACKOFF_SECS

        for attempt in range(1, max_attempts + 1):
            try:
                response = provider.invoke(messages, **invoke_kwargs)
                active_breaker.record_success(provider_name)
                result: str | BaseMessage = extract_text_content(response) if parse_to_str else response
                if return_metadata:
                    return result, {"provider_used": provider_name, "attempts": attempt}
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_retryable(exc) and attempt < max_attempts:
                    logger.warning("Retryable error on %s: %s — backing off %.1fs", provider_name, exc, backoff)
                    time.sleep(backoff)
                    backoff *= _BACKOFF_MULTIPLIER
                else:
                    active_breaker.record_failure(provider_name)
                    logger.warning("%s failed: %s", provider_name, exc)
                    break

    logger.error("All LLM providers in the waterfall failed.")
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("All LLM providers in the waterfall failed.")


# ======================================================================
# Convenience: chain-compatible wrapper
# ======================================================================

def get_llm_with_fallback(*, use_small_model: bool = False, **kwargs: Any) -> BaseChatModel:
    """Return the highest-priority configured LLM with ``.with_fallbacks()``."""
    providers = _collect_providers(use_small_model=use_small_model, **kwargs)
    if not providers:
        raise RuntimeError("No LLM providers are configured in settings!")

    primary, *fallbacks = providers
    if fallbacks:
        return primary.with_fallbacks(fallbacks)
    return primary

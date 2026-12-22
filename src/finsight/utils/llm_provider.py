"""Unified LLM provider with automatic 3-tier waterfall fallback.

Strategy
--------
1. **Primary** — Groq Cloud (Fastest inference)
2. **Fallback 1** — Google Gemini Flash
3. **Fallback 2** — Cohere Command-A

All factory helpers return **LangChain-compatible** ``BaseChatModel`` instances.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from langchain_cohere import ChatCohere
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from finsight.config import settings

logger = logging.getLogger(__name__)

# Retryable HTTP status codes
_RETRYABLE_STATUS_CODES: set[int] = {429, 500, 502, 503, 504}
_INITIAL_BACKOFF_SECS: float = 1.0
_BACKOFF_MULTIPLIER: float = 2.0


# ======================================================================
# Factory helpers
# ======================================================================

def get_llm(**kwargs: Any) -> BaseChatModel:
    """Return the primary Groq language model."""
    api_key = kwargs.pop("api_key", None)
    if not api_key and not settings.has_groq_key():
        raise ValueError("Groq API key not configured")

    model = kwargs.pop("model", None) or settings.groq_model
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    max_retries = kwargs.pop("max_retries", 0)

    return ChatGroq(
        model=model,
        api_key=api_key or settings.groq_api_key,
        temperature=temperature if temperature is not None else settings.llm_temperature,
        max_tokens=max_tokens if max_tokens is not None else settings.llm_max_tokens,
        # Set max_retries to 0 so we immediately failover to Gemini on 429s
        max_retries=max_retries,
        **kwargs,
    )


def get_fallback_llm(**kwargs: Any) -> BaseChatModel:
    """Return the Google Gemini fallback model."""
    api_key = kwargs.pop("google_api_key", None) or kwargs.pop("api_key", None)
    if not api_key and not settings.has_google_key():
        raise ValueError("Google API key not configured")

    model = kwargs.pop("model", None) or settings.gemini_model
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    max_retries = kwargs.pop("max_retries", 0)

    init_kwargs: dict[str, Any] = {
        "model": model,
        "google_api_key": api_key or settings.google_api_key,
        "temperature": temperature if temperature is not None else settings.llm_temperature,
        "max_output_tokens": max_tokens if max_tokens is not None else settings.llm_max_tokens,
        "max_retries": max_retries,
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

    return ChatCohere(
        model=model,
        cohere_api_key=api_key or settings.cohere_api_key,
        temperature=temperature if temperature is not None else settings.llm_temperature,
        max_tokens=max_tokens if max_tokens is not None else settings.llm_max_tokens,
        max_retries=max_retries,
        **kwargs,
    )


def _collect_providers(**kwargs: Any) -> list[BaseChatModel]:
    """Instantiate all configured LLM providers in priority order."""
    factories: tuple[Callable[..., BaseChatModel], ...] = (
        get_llm,
        get_fallback_llm,
        get_cohere_llm,
    )
    providers: list[BaseChatModel] = []
    for factory in factories:
        try:
            providers.append(factory(**dict(kwargs)))
        except ValueError:
            continue
    return providers


# ======================================================================
# Invocation with automatic waterfall fallback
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
    )
    return any(s in exc_str for s in retryable_substrings)


def invoke_with_fallback(
    prompt: str | list[BaseMessage] | ChatPromptTemplate,
    *,
    parse_to_str: bool = True,
    max_tokens: int | None = None,
    temperature: float | None = None,
    **invoke_kwargs: Any,
) -> str | BaseMessage:
    """Invoke the LLM with a 3-tier waterfall fallback: Groq -> Gemini -> Cohere."""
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

    providers = _collect_providers(**provider_kwargs)
    if not providers:
        raise RuntimeError("No LLM providers are configured in settings!")

    last_exc: Exception | None = None
    max_retries = settings.llm_max_retries

    for i, provider in enumerate(providers):
        provider_name = type(provider).__name__
        max_attempts = max_retries if i == 0 else 1
        backoff = _INITIAL_BACKOFF_SECS

        for attempt in range(1, max_attempts + 1):
            try:
                logger.debug("Invoking %s (attempt %d/%d)", provider_name, attempt, max_attempts)
                response = provider.invoke(messages, **invoke_kwargs)
                logger.info("Successfully received response from %s", provider_name)
                return response.content if parse_to_str else response
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_retryable(exc) and attempt < max_attempts:
                    logger.warning(
                        "Retryable error on %s: %s — backing off %.1fs",
                        provider_name,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)
                    backoff *= _BACKOFF_MULTIPLIER
                else:
                    logger.warning("%s failed: %s", provider_name, exc)
                    break

    logger.error("All LLM providers in the waterfall failed.")
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("All LLM providers in the waterfall failed.")


# ======================================================================
# Convenience: chain-compatible wrapper
# ======================================================================

def get_llm_with_fallback(**kwargs: Any) -> BaseChatModel:
    """Return the highest-priority configured LLM with ``.with_fallbacks()``."""
    providers = _collect_providers(**kwargs)
    if not providers:
        raise RuntimeError("No LLM providers are configured in settings!")

    primary, *fallbacks = providers
    if fallbacks:
        return primary.with_fallbacks(fallbacks)
    return primary

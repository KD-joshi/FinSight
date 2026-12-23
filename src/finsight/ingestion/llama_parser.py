"""Shared document parsing helper powered by the unified ``llama-cloud`` SDK."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from finsight.config import settings

logger = logging.getLogger(__name__)


def get_llama_api_key() -> str | None:
    """Return the configured LlamaCloud API key (supporting legacy env var name)."""
    return settings.llama_cloud_api_key or settings.llama_parse_api_key


def _extract_markdown(result: Any) -> str:
    """Extract Markdown text from a ``ParsingGetResponse`` object."""
    markdown_full = getattr(result, "markdown_full", None)
    if isinstance(markdown_full, str) and markdown_full.strip():
        return markdown_full

    markdown = getattr(result, "markdown", None)
    pages = getattr(markdown, "pages", None) if markdown is not None else None
    if pages:
        chunks = [
            page.markdown
            for page in pages
            if getattr(page, "markdown", None) and getattr(page, "success", True)
        ]
        if chunks:
            return "\n\n".join(chunks)

    text_full = getattr(result, "text_full", None)
    if isinstance(text_full, str) and text_full.strip():
        return text_full

    return ""


def parse_file_to_markdown(
    file_path: str | Path,
    *,
    api_key: str | None = None,
    tier: str | None = None,
    timeout: float = 180.0,
    client: Any | None = None,
) -> str:
    """Upload and parse a local document to Markdown using LlamaCloud v2."""
    resolved_key = api_key or get_llama_api_key()
    if client is None and not resolved_key:
        raise RuntimeError("LLAMA_CLOUD_API_KEY / LLAMA_PARSE_API_KEY is not configured.")

    if client is None:
        from llama_cloud import LlamaCloud

        client = LlamaCloud(api_key=resolved_key)

    active_tier = tier or settings.llama_parse_tier
    path = Path(file_path)
    with path.open("rb") as fh:
        file_obj = client.files.create(file=fh, purpose="parse")

    result = client.parsing.parse(
        file_id=file_obj.id,
        tier=active_tier,
        version="latest",
        expand=["markdown", "markdown_full"],
        timeout=timeout,
    )
    return _extract_markdown(result)

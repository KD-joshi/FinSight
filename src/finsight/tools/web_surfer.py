"""Autonomous web search and safe document ingestion tool."""

from __future__ import annotations

import logging
import os
import re
import tempfile

from langchain_core.documents import Document
from llama_parse import LlamaParse
from tavily import TavilyClient

from finsight.config import settings
from finsight.ingestion.document_processor import chunk_document
from finsight.ingestion.vector_store import get_vector_store
from finsight.tools.safe_http import (
    DownloadTooLargeError,
    UnsafeURLError,
    extract_text_from_html,
    is_pdf_response,
    safe_fetch,
)
from finsight.utils.query_cache import query_cache

logger = logging.getLogger(__name__)


def _resolve_edgar_primary_url(index_url: str, headers: dict[str, str], max_bytes: int) -> str | None:
    """Resolve an SEC EDGAR index page to its primary filing document URL."""
    idx_resp = safe_fetch(index_url, headers=headers, timeout=10.0, max_bytes=max_bytes)
    html = idx_resp.content.decode("utf-8", errors="replace")
    matches = re.findall(r'<a href="(/Archives/edgar/data/[^"]+\.htm(?:l)?)"', html)
    primary_links = [
        m for m in matches if not m.endswith("-index.htm") and not m.endswith("-index.html")
    ]
    if not primary_links:
        return None
    return "https://www.sec.gov" + primary_links[0]


def surf_and_ingest(
    query: str,
    namespace: str = "finsight",
    extra_metadata: dict | None = None,
) -> list[Document]:
    """Search the web via Tavily, safely fetch PDFs/HTML, and ingest chunks into Pinecone."""
    extra_metadata = extra_metadata or {}
    if not settings.tavily_api_key or not settings.llama_parse_api_key:
        logger.error("Missing API keys for Tavily or LlamaParse.")
        return []

    tavily = TavilyClient(api_key=settings.tavily_api_key)
    parser = LlamaParse(api_key=settings.llama_parse_api_key, result_type="markdown")
    vector_store = get_vector_store(namespace)
    max_bytes = settings.max_web_download_mb * 1024 * 1024
    headers = {"User-Agent": settings.sec_user_agent}

    logger.info("Surfing the web for: %s", query)

    try:
        response = tavily.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            exclude_domains=[
                "youtube.com",
                "forbes.com",
                "bloomberg.com",
                "wsj.com",
                "ft.com",
                "seekingalpha.com",
                "barrons.com",
            ],
        )
        results = response.get("results", [])
        if not results:
            logger.warning("No web results found.")
            return []

        ingested_docs: list[Document] = []

        for res in results:
            url = res.get("url") or ""
            title = res.get("title", "Web Document")
            content = res.get("content", "")

            logger.info("Found web resource: %s (%s)", title, url)

            # Resolve SEC EDGAR index page to the actual primary filing HTML.
            if (
                url
                and "sec.gov/Archives/edgar/data/" in url
                and (url.endswith("-index.htm") or url.endswith("-index.html"))
            ):
                try:
                    resolved = _resolve_edgar_primary_url(url, headers=headers, max_bytes=max_bytes)
                    if resolved:
                        logger.info("Resolved EDGAR index to primary document: %s", resolved)
                        doc_resp = safe_fetch(resolved, headers=headers, timeout=15.0, max_bytes=max_bytes)
                        url = doc_resp.final_url
                        content = extract_text_from_html(doc_resp.content.decode("utf-8", errors="replace"))
                except (UnsafeURLError, DownloadTooLargeError) as exc:
                    logger.warning("Blocked unsafe/oversized EDGAR URL %s: %s", url, exc)
                    continue
                except Exception as exc:
                    logger.warning("Failed to resolve SEC index page %s: %s", url, exc)

            # Try fetching PDFs (detected via URL path, MIME type, or magic bytes)
            should_fetch_pdf = bool(url) and (".pdf" in url.lower())
            if should_fetch_pdf:
                tmp_path: str | None = None
                try:
                    resp = safe_fetch(url, headers=headers, timeout=15.0, max_bytes=max_bytes)
                    if is_pdf_response(resp.final_url, resp.content_type, resp.content):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(resp.content)
                            tmp_path = tmp.name

                        logger.info("Parsing PDF with LlamaParse...")
                        parsed_docs = parser.load_data(tmp_path)
                        if parsed_docs:
                            markdown_text = "\n".join(d.text for d in parsed_docs)
                            metadata = {
                                "source": resp.final_url,
                                "title": title,
                                "type": "pdf_web",
                                **extra_metadata,
                            }
                            chunks = chunk_document(markdown_text, metadata=metadata)
                            if chunks:
                                vector_store.add_documents(chunks)
                                query_cache.bump_scope_revision(namespace)
                                ingested_docs.extend(chunks)
                        continue
                    # Non-PDF response served at a URL containing ".pdf": fall through with stripped text.
                    content = extract_text_from_html(resp.content.decode("utf-8", errors="replace"))
                except (UnsafeURLError, DownloadTooLargeError) as exc:
                    logger.warning("Blocked unsafe/oversized PDF URL %s: %s", url, exc)
                    continue
                except Exception as exc:
                    logger.error("Failed to process PDF %s: %s", url, exc)
                    continue
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)

            clean_content = (
                extract_text_from_html(content)
                if "<html" in content.lower() or "<div" in content.lower() or "<p>" in content.lower()
                else content
            )
            if not clean_content.strip():
                continue

            metadata = {
                "source": url,
                "title": title,
                "type": "html_web",
                **extra_metadata,
            }
            chunks = chunk_document(clean_content, metadata=metadata)
            if chunks:
                vector_store.add_documents(chunks)
                query_cache.bump_scope_revision(namespace)
                ingested_docs.extend(chunks)

        return ingested_docs
    except Exception as exc:
        logger.error("Web surfing failed: %s", exc)
        return []

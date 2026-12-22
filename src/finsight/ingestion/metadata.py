"""Canonical document metadata schema and ticker normalization helpers."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

# Lightweight seed mapping used before Phase 3 adds full SEC company_tickers.json sync.
COMMON_COMPANY_TO_TICKER: dict[str, str] = {
    "apple": "AAPL",
    "apple inc": "AAPL",
    "aapl": "AAPL",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "google llc": "GOOGL",
    "googl": "GOOGL",
    "goog": "GOOG",
    "tesla": "TSLA",
    "tesla inc": "TSLA",
    "tsla": "TSLA",
    "microsoft": "MSFT",
    "microsoft corporation": "MSFT",
    "msft": "MSFT",
    "amazon": "AMZN",
    "amazon.com": "AMZN",
    "amzn": "AMZN",
    "nvidia": "NVDA",
    "nvidia corporation": "NVDA",
    "nvda": "NVDA",
    "meta": "META",
    "meta platforms": "META",
    "facebook": "META",
    "berkshire hathaway": "BRK.B",
    "jpmorgan": "JPM",
    "jpmorgan chase": "JPM",
    "jpm": "JPM",
}


class DocumentMetadata(BaseModel):
    """Canonical metadata attached to ingested document chunks."""

    model_config = ConfigDict(extra="allow")

    source: str | None = None
    source_file: str | None = None
    source_url: str | None = None
    title: str | None = None
    type: str | None = Field(
        default=None,
        description="Document origin type (e.g. 'sec_filing', 'user_upload', 'pdf_web', 'html_web').",
    )
    ticker: str | None = None
    company_name: str | None = None
    cik: str | None = None
    filing_type: str | None = None
    fiscal_year: str | None = None
    fiscal_period: str | None = None
    section_item: str | None = None
    page_number: int | None = None
    accession_number: str | None = None
    trust_tier: str | None = None
    chunk_index: int | None = None
    total_chunks: int | None = None


def normalize_ticker(
    ticker: str | None = None,
    company_name: str | None = None,
) -> str | None:
    """Normalize an extracted ticker or company name to an uppercase ticker symbol."""
    if ticker and ticker.strip():
        cleaned = ticker.strip().upper().lstrip("$")
        return cleaned

    if company_name and company_name.strip():
        key = re.sub(r"[.,]", "", company_name.strip().lower())
        key = re.sub(r"\s+", " ", key)
        if key in COMMON_COMPANY_TO_TICKER:
            return COMMON_COMPANY_TO_TICKER[key]
        # Try stripping common corporate suffixes
        stripped = re.sub(r"\s+(inc|corp|corporation|ltd|plc|llc|co)$", "", key)
        if stripped in COMMON_COMPANY_TO_TICKER:
            return COMMON_COMPANY_TO_TICKER[stripped]
    return None


def doc_content_key(doc: Document) -> str:
    """Build a deterministic, cross-process SHA-256 deduplication key for a chunk.

    Uses normalized full chunk content plus identifying metadata so identical
    SEC boilerplate headers or truncated prefixes do not collide.
    """
    normalized_text = " ".join(doc.page_content.split())
    source = str(doc.metadata.get("source") or doc.metadata.get("source_file") or "")
    chunk_id = str(doc.metadata.get("chunk_id") or doc.metadata.get("chunk_index") or "")
    payload = f"{source}\0{chunk_id}\0{normalized_text}".encode()
    return hashlib.sha256(payload).hexdigest()


def build_metadata_dict(**kwargs: Any) -> dict[str, Any]:
    """Validate metadata with ``DocumentMetadata`` and drop ``None`` values."""
    model = DocumentMetadata(**kwargs)
    return {k: v for k, v in model.model_dump().items() if v is not None}

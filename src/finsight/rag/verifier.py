"""Structured [C1] citation builder and programmatic numeric/citation verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

_CITATION_TAG_RE = re.compile(r"\[C(\d+)\]")
# Matches alternate LLM citation styles: 【C1】, 【C3†L2-L4】, (C1, C2), [C1, C2]
_ALT_CITATION_BLOCK_RE = re.compile(
    r"(?:【(?P<lent>[^】]+)】|\[(?P<brack>C\d+(?:†[^\]\s,]+)?(?:\s*,\s*C\d+(?:†[^\]\s,]+)?)*)\]|\((?P<paren>C\d+(?:\s*,\s*C\d+)*)\))"
)
_SINGLE_C_ID_RE = re.compile(r"^C(\d+)(?:†[^\s,]+)?$")
_ABSTAIN_HINT_RE = re.compile(
    r"(don't have enough information|do not have enough information|"
    r"not enough information|no relevant documents|unable to find|"
    r"cannot verify|encountered an error)",
    re.IGNORECASE,
)
# Matches financial values such as "$391.035 billion", "$383,285 million", "$1.5B", "46.2%"
_FINANCIAL_NUMBER_RE = re.compile(
    r"(?<!\w)(\$?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?|\$?\s*\d+(?:\.\d+)?)\s*"
    r"(trillion|billion|million|thousand|tn|bn|mm|[TBMK]|%)?(?!\w)",
    re.IGNORECASE,
)

_SCALE_MULTIPLIERS: dict[str, float] = {
    "trillion": 1e12,
    "tn": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "mm": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}


@dataclass(frozen=True)
class VerificationReport:
    passed: bool
    invalid_citations: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    reasoning: str = ""


def build_structured_citations(
    documents: list[Document],
    *,
    max_quote_chars: int = 240,
) -> list[dict[str, Any]]:
    """Assign deterministic ``C1..Cn`` citation records to retrieved documents."""
    citations: list[dict[str, Any]] = []
    for idx, doc in enumerate(documents, 1):
        meta = doc.metadata or {}
        source = str(meta.get("source") or meta.get("source_file") or f"Document {idx}")
        url = str(meta.get("source_url") or (source if source.startswith("http") else "")) or None
        snippet = " ".join(doc.page_content.split())[:max_quote_chars]
        citations.append({
            "citation_id": f"C{idx}",
            "chunk_id": meta.get("chunk_id"),
            "doc_id": meta.get("doc_id") or meta.get("accession_number"),
            "title": meta.get("title") or meta.get("filing_type") or source.split("/")[-1],
            "ticker": meta.get("ticker"),
            "filing_type": meta.get("filing_type"),
            "fiscal_year": meta.get("fiscal_year"),
            "section": meta.get("section_item") or meta.get("section"),
            "page_number": meta.get("page_number"),
            "url": url,
            "source": source,
            "quote_span": snippet,
            "trust_tier": meta.get("trust_tier"),
        })
    return citations


def _parse_scaled_numbers(text: str, *, include_bare_small: bool) -> list[tuple[str, float, bool]]:
    """Extract ``(raw_label, normalized_value, is_percent)`` tuples from ``text``."""
    cleaned = _CITATION_TAG_RE.sub(" ", text)
    results: list[tuple[str, float, bool]] = []

    for match in _FINANCIAL_NUMBER_RE.finditer(cleaned):
        raw_num = match.group(1)
        raw_unit = (match.group(2) or "").strip()
        has_dollar = "$" in raw_num
        num_str = raw_num.replace("$", "").replace(",", "").strip()
        if not num_str:
            continue
        try:
            base = float(num_str)
        except ValueError:
            continue

        unit_lower = raw_unit.lower()
        is_percent = unit_lower == "%"
        scale = _SCALE_MULTIPLIERS.get(unit_lower, 1.0)

        # Skip calendar years, tiny list numbers, and unscaled generic integers unless $-prefixed / % / scaled.
        if not has_dollar and not is_percent and scale == 1.0:
            if not include_bare_small:
                continue
            if 1990 <= base <= 2035 and base.is_integer():
                continue

        if not include_bare_small and 1990 <= base <= 2035 and base.is_integer() and not has_dollar and not is_percent and scale == 1.0:
            continue

        results.append((match.group(0).strip(), base * scale, is_percent))
    return results


def _values_match(claim_val: float, claim_pct: bool, source_vals: list[tuple[float, bool]], rel_tol: float) -> bool:
    for src_val, src_pct in source_vals:
        if claim_pct != src_pct:
            continue
        if claim_val == 0 and src_val == 0:
            return True
        # Match direct value OR cross-unit scale (e.g. table says "in millions": 383285 vs "$383.285 billion").
        for multiplier in (1.0, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
            scaled = src_val * multiplier
            denom = max(abs(claim_val), abs(scaled), 1e-9)
            if abs(claim_val - scaled) / denom <= rel_tol:
                return True
    return False


def normalize_citation_tags(text: str) -> str:
    """Normalize alternate LLM citation markers to ASCII ``[C#]`` tags.

    Handles ``【C1】``, ``【C3†L2-L4】``, ``(C1, C2)``, and ``[C1, C2]`` without
    altering non-citation parentheticals such as ``(CY2024)`` or ``(Class A)``.
    """
    if not text:
        return ""

    def _replace(match: re.Match[str]) -> str:
        raw_inner = match.group("lent") or match.group("brack") or match.group("paren") or ""
        parts = [p.strip() for p in raw_inner.split(",") if p.strip()]
        if not parts:
            return match.group(0)
        ids: list[str] = []
        for part in parts:
            id_match = _SINGLE_C_ID_RE.match(part)
            if not id_match:
                return match.group(0)
            ids.append(f"[C{id_match.group(1)}]")
        return ", ".join(ids)

    return _ALT_CITATION_BLOCK_RE.sub(_replace, text)


def verify_citations_and_numbers(
    draft: str,
    citations: list[dict[str, Any]],
    documents: list[Document],
    *,
    rel_tolerance: float = 0.02,
    require_citations: bool = False,
) -> VerificationReport:
    """Deterministically verify inline ``[C#]`` tags and financial numbers against sources."""
    if not draft or not documents:
        return VerificationReport(passed=True, reasoning="No draft/documents to check.")

    normalized = normalize_citation_tags(draft)
    valid_ids = {c["citation_id"] for c in citations}
    referenced = [f"C{num}" for num in _CITATION_TAG_RE.findall(normalized)]
    invalid_citations = sorted({cid for cid in referenced if cid not in valid_ids})

    missing_citations = (
        require_citations
        and bool(valid_ids)
        and not referenced
        and not _ABSTAIN_HINT_RE.search(normalized)
    )

    # Collect all source numeric values across retrieved documents.
    source_vals: list[tuple[float, bool]] = []
    for doc in documents:
        for _, val, is_pct in _parse_scaled_numbers(doc.page_content, include_bare_small=True):
            source_vals.append((val, is_pct))

    # Extract explicit financial figures ($, %, billion/million/thousand/B/M/K) from draft.
    unsupported_numbers: list[str] = []
    seen_labels: set[str] = set()
    for label, val, is_pct in _parse_scaled_numbers(normalized, include_bare_small=False):
        if label in seen_labels:
            continue
        seen_labels.add(label)
        if source_vals and not _values_match(val, is_pct, source_vals, rel_tolerance):
            unsupported_numbers.append(label)

    if invalid_citations or unsupported_numbers or missing_citations:
        parts: list[str] = []
        if invalid_citations:
            parts.append(f"Invalid citation(s): {', '.join(invalid_citations)}")
        if missing_citations:
            parts.append("Missing inline [C#] citations despite retrieved sources.")
        if unsupported_numbers:
            parts.append(f"Unsupported numeric figure(s): {', '.join(unsupported_numbers)}")
        return VerificationReport(
            passed=False,
            invalid_citations=invalid_citations,
            unsupported_numbers=unsupported_numbers,
            reasoning="; ".join(parts),
        )

    return VerificationReport(passed=True, reasoning="Citations and numeric figures verified.")

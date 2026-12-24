"""Tests for [C1] citation builder and programmatic numeric/citation verifier."""

from __future__ import annotations

from langchain_core.documents import Document

from finsight.rag.verifier import (
    build_structured_citations,
    normalize_citation_tags,
    verify_citations_and_numbers,
)


def test_build_structured_citations_assigns_sequential_ids():
    docs = [
        Document(
            page_content="Apple FY2024 net sales were $391,035 million.",
            metadata={
                "chunk_id": "chk-1",
                "accession_number": "0000320193-24-000123",
                "ticker": "AAPL",
                "filing_type": "10-K",
                "fiscal_year": "2024",
                "section_item": "Item 8",
                "source": "https://www.sec.gov/Archives/edgar/data/320193/filing.htm",
            },
        ),
        Document(
            page_content="Tesla FY2024 revenue was $97.69 billion.",
            metadata={"source": "tsla_10k.html", "ticker": "TSLA"},
        ),
    ]
    cits = build_structured_citations(docs)
    assert [c["citation_id"] for c in cits] == ["C1", "C2"]
    assert cits[0]["url"] == "https://www.sec.gov/Archives/edgar/data/320193/filing.htm"
    assert cits[1]["url"] is None
    assert "391,035" in cits[0]["quote_span"]


def test_verifier_allows_cross_unit_scale_and_valid_citations():
    docs = [Document(page_content="Apple total net sales (in millions): $383,285 for FY2023. Gross margin was 44.1%.", metadata={"source": "10-K"})]
    cits = build_structured_citations(docs)
    draft = "In fiscal year 2023, Apple's revenue was $383.285 billion with a 44.1% gross margin [C1]."
    report = verify_citations_and_numbers(draft, cits, docs)
    assert report.passed is True
    assert report.invalid_citations == []
    assert report.unsupported_numbers == []


def test_verifier_catches_invalid_citation_and_hallucinated_number():
    docs = [Document(page_content="Apple net sales were $391,035 million in FY2024.", metadata={"source": "10-K"})]
    cits = build_structured_citations(docs)
    draft = "Apple earned $512.0 billion in FY2024 [C1][C9]."
    report = verify_citations_and_numbers(draft, cits, docs)
    assert report.passed is False
    assert report.invalid_citations == ["C9"]
    assert "$512.0 billion" in report.unsupported_numbers


def test_normalize_citation_tags_handles_alternate_llm_formats():
    raw = (
        "Revenue hit $391B【C1】 and capex was $200B【C3†L2-L4】【C4†L1-L2】 "
        "with margins improving (C1, C2) and guidance [C5, C6] (CY2025) (Class A)."
    )
    normalized = normalize_citation_tags(raw)
    assert normalized == (
        "Revenue hit $391B[C1] and capex was $200B[C3][C4] "
        "with margins improving [C1], [C2] and guidance [C5], [C6] (CY2025) (Class A)."
    )


def test_verifier_normalizes_unicode_tags_and_enforces_require_citations():
    docs = [Document(page_content="Apple FY2024 revenue was $391B.", metadata={"source": "10-K"})]
    cits = build_structured_citations(docs)

    # Alternate valid tag passes and invalid unicode tag is caught
    assert verify_citations_and_numbers("Revenue was $391B【C1】.", cits, docs, require_citations=True).passed is True
    bad = verify_citations_and_numbers("Revenue was $391B【C9†L1-L2】.", cits, docs, require_citations=True)
    assert bad.passed is False
    assert bad.invalid_citations == ["C9"]

    # Missing citations fail when require_citations=True (except abstention)
    missing = verify_citations_and_numbers("Revenue was $391B.", cits, docs, require_citations=True)
    assert missing.passed is False
    assert "Missing inline [C#] citations" in missing.reasoning

    abstain = verify_citations_and_numbers(
        "Based on the available documents, I don't have enough information to answer.",
        cits,
        docs,
        require_citations=True,
    )
    assert abstain.passed is True

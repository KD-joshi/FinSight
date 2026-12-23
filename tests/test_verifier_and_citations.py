"""Tests for [C1] citation builder and programmatic numeric/citation verifier."""

from __future__ import annotations

from langchain_core.documents import Document

from finsight.rag.verifier import build_structured_citations, verify_citations_and_numbers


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

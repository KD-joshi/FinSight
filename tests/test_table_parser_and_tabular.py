"""Tests for table-aware SEC HTML/iXBRL parsing, atomic chunking, and CSV/XLSX SQLite tool."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from finsight.ingestion.document_processor import chunk_document, parse_html_to_markdown
from finsight.ingestion.tabular import load_tabular_to_sqlite, query_sqlite_readonly


def test_parse_html_to_markdown_preserves_tables_and_strips_ixbrl():
    html = """
    <html><body>
      <ix:header><ix:hidden>us-gaap:HiddenJunk</ix:hidden></ix:header>
      <script>bad()</script>
      <p>Item 7. Management's Discussion and Analysis</p>
      <table>
        <tr><th>Metric</th><th></th><th>FY2024</th><th>FY2023</th></tr>
        <tr><td>Revenue</td><td></td><td>$391,035</td><td>$383,285</td></tr>
        <tr><td>Net Income</td><td></td><td>$93,736</td><td>$96,995</td></tr>
      </table>
    </body></html>
    """
    md = parse_html_to_markdown(html)
    assert "HiddenJunk" not in md
    assert "bad()" not in md
    assert "## Item 7." in md
    assert "| Metric | FY2024 | FY2023 |" in md
    assert "| Revenue | $391,035 | $383,285 |" in md


def test_chunk_document_keeps_tables_atomic_and_repeats_headers():
    rows = "\n".join(f"| Metric {i} | ${i * 100}M | ${i * 90}M |" for i in range(1, 20))
    md = f"## Item 8. Financial Statements\n\n| Metric | FY2024 | FY2023 |\n| --- | --- | --- |\n{rows}"
    chunks = chunk_document(
        md,
        metadata={"ticker": "AAPL", "filing_type": "10-K", "fiscal_year": "2024"},
        chunk_size=260,
        chunk_overlap=40,
    )
    table_chunks = [c for c in chunks if "| Metric 1 |" in c.page_content or "| Metric 15 |" in c.page_content]
    assert len(table_chunks) >= 2
    for c in table_chunks:
        assert "[AAPL | 10-K | FY2024" in c.page_content
        assert "| Metric | FY2024 | FY2023 |" in c.page_content
        assert "| --- | --- | --- |" in c.page_content


def test_parse_real_cached_sec_filing_smoke():
    cache_dir = Path(__file__).resolve().parents[1] / "data" / "cache"
    matches = sorted(cache_dir.glob("AAPL_10-K_*_primary.html"))
    if not matches:
        pytest.skip("No cached AAPL 10-K HTML available locally.")
    md = parse_html_to_markdown(matches[0].read_text(encoding="utf-8", errors="replace")[:250_000])
    assert len(md) > 1000
    assert "|" in md


def test_tabular_sqlite_loader_and_readonly_guard(tmp_path):
    csv_path = tmp_path / "Quarterly Sales.csv"
    pd.DataFrame({"quarter": ["Q1", "Q2", "Q3"], "revenue": [100, 120, 150]}).to_csv(csv_path, index=False)
    db_path = tmp_path / "tabular.sqlite"

    summaries = load_tabular_to_sqlite(csv_path, db_path)
    assert len(summaries) == 1
    assert summaries[0]["table_name"] == "quarterly_sales"
    assert summaries[0]["row_count"] == 3
    assert "| quarter | revenue |" in summaries[0]["markdown_preview"]

    rows = query_sqlite_readonly(db_path, "SELECT SUM(revenue) AS total FROM quarterly_sales")
    assert rows == [{"total": 370}]

    for bad_sql in (
        "DROP TABLE quarterly_sales",
        "SELECT 1; DROP TABLE quarterly_sales",
        "DELETE FROM quarterly_sales",
        "ATTACH DATABASE 'x.db' AS x",
    ):
        with pytest.raises(ValueError):
            query_sqlite_readonly(db_path, bad_sql)

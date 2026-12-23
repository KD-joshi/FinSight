"""Structured ingestion and read-only SQL querying for CSV/XLSX uploads."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

_SAFE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum|reindex|begin|commit|rollback)\b",
    re.IGNORECASE,
)


def _safe_identifier(name: str, fallback: str = "table_1") -> str:
    cleaned = _SAFE_IDENT_RE.sub("_", str(name).strip().lower()).strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned[:64]


def load_tabular_to_sqlite(file_path: Path | str, db_path: Path | str) -> list[dict[str, Any]]:
    """Load CSV or XLSX sheets into a queryable SQLite database.

    Returns table summaries (name, columns, row_count, markdown_preview).
    """
    src = Path(file_path)
    ext = src.suffix.lower()
    if ext == ".csv":
        sheets = {_safe_identifier(src.stem): pd.read_csv(src)}
    elif ext in {".xlsx", ".xls"}:
        workbook = pd.read_excel(src, sheet_name=None)
        sheets = {_safe_identifier(name, f"sheet_{i}"): df for i, (name, df) in enumerate(workbook.items(), 1)}
    else:
        raise ValueError(f"Unsupported tabular file extension: {ext!r}")

    summaries: list[dict[str, Any]] = []
    conn = sqlite3.connect(str(db_path))
    try:
        for table_name, df in sheets.items():
            clean_cols = [_safe_identifier(col, f"col_{i}") for i, col in enumerate(df.columns, 1)]
            df_copy = df.copy()
            df_copy.columns = clean_cols
            df_copy.to_sql(table_name, conn, if_exists="replace", index=False)
            preview_df = df_copy.head(10)
            summaries.append({
                "table_name": table_name,
                "columns": clean_cols,
                "row_count": int(len(df_copy)),
                "markdown_preview": _dataframe_to_markdown(preview_df),
            })
    finally:
        conn.close()
    return summaries


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table without optional tabulate dep."""
    if df.empty and len(df.columns) == 0:
        return ""
    headers = [str(c).replace("|", "\\|") for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = ["" if pd.isna(val) else str(val).replace("|", "\\|").replace("\n", " ") for val in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def query_sqlite_readonly(db_path: Path | str, sql: str, *, max_rows: int = 100) -> list[dict[str, Any]]:
    """Execute a single read-only ``SELECT`` query against a tabular SQLite DB."""
    stripped = (sql or "").strip().rstrip(";")
    if not stripped:
        raise ValueError("SQL query cannot be empty.")
    if ";" in stripped:
        raise ValueError("Only a single SELECT statement is allowed.")
    if not stripped.lower().startswith("select"):
        raise ValueError("Only SELECT queries are allowed.")
    if _FORBIDDEN_SQL_RE.search(stripped):
        raise ValueError("Disallowed SQL keyword detected.")

    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(stripped).fetchmany(max_rows)
        return [dict(row) for row in rows]
    finally:
        conn.close()

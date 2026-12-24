"""Process financial documents: table-aware parse → atomic chunk → attach metadata.

Pipeline
--------
1. **Parse** — Optional ``docling`` if installed, otherwise a fast,
   table-aware BeautifulSoup HTML/iXBRL → Markdown converter that preserves
   financial tables, strips ``<ix:header>``/``<ix:hidden>`` noise, and
   promotes SEC Form 10-K/10-Q ``Item`` headings.
2. **Chunk** — Splits prose via ``RecursiveCharacterTextSplitter`` while
   keeping Markdown tables **atomic** (never split mid-row; repeating the
   table header + separator row when a large table must span chunks).
3. **Enrich** — Prepends compact contextual headers
   (``Company | Ticker | Filing | FY | Section``) and validates canonical
   metadata via ``DocumentMetadata``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from finsight.config import settings
from finsight.ingestion.metadata import build_metadata_dict

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".htm", ".html", ".txt"}
_STRIP_TAGS = ("script", "style", "noscript", "svg", "iframe", "object", "embed")

_FISCAL_YEAR_PATTERN = re.compile(
    r"(?:fiscal\s+year|year)\s+ended?\s+\w+\s+\d{1,2},?\s+(\d{4})",
    re.IGNORECASE,
)
_ITEM_HEADING_PATTERN = re.compile(
    r"^(item\s+(?:1a|1b|1c|1|2|3|4|5|6|7a|7|8|9a|9b|9|10|11|12|13|14|15)\b[^\n]{0,120})",
    re.IGNORECASE,
)
_BOILERPLATE_SEC_PATTERN = re.compile(
    r"(title of each class|trading symbol\(s\)|name of each exchange on which registered|"
    r"pursuant to the requirements of section 13|power of attorney|exhibit index|"
    r"securities registered pursuant to section 12\(b\)|"
    r"indicate by check mark whether the registrant)",
    re.IGNORECASE,
)
_TOC_LINE_PATTERN = re.compile(r"\|\s*item\s+\d+[a-z]?\.?\s*\|.*\|\s*\d{1,3}\s*\|", re.IGNORECASE)


def is_boilerplate_sec_chunk(text: str) -> bool:
    """Return *True* for SEC cover-page, ToC, signature, and exchange-listing boilerplate."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    if _BOILERPLATE_SEC_PATTERN.search(stripped):
        return True
    toc_hits = len(_TOC_LINE_PATTERN.findall(stripped))
    if toc_hits >= 2:
        return True
    lowered = stripped.lower()
    if "table of contents" in lowered and len(re.findall(r"\bitem\s+\d+", lowered)) >= 3:
        return True
    return False


# ======================================================================
# 1. Document Parsing (Table-Aware HTML/iXBRL → Markdown)
# ======================================================================

def _extract_primary_doc(file_path: Path) -> Path:
    """Extract the primary 10-K/10-Q HTML/text block from full-submission.txt."""
    if file_path.name != "full-submission.txt":
        return file_path

    logger.info("Extracting primary document from SEC full submission: %s", file_path.name)
    content = file_path.read_text(encoding="utf-8", errors="ignore")
    documents = re.findall(r"<DOCUMENT>([\s\S]*?)</DOCUMENT>", content)

    primary_doc_text = ""
    for doc in documents:
        doc_type_match = re.search(r"<TYPE>(\S+)", doc)
        if doc_type_match and doc_type_match.group(1).upper() in ("10-K", "10-Q"):
            text_match = re.search(r"<TEXT>([\s\S]*?)</TEXT>", doc, re.IGNORECASE)
            if text_match:
                primary_doc_text = text_match.group(1).strip()
                break

    if not primary_doc_text:
        logger.warning("No primary 10-K/10-Q block found in %s; using full file.", file_path.name)
        return file_path

    unique_name = f"{file_path.parents[2].name}_{file_path.parents[1].name}_{file_path.parent.name}_primary.html"
    temp_path = settings.cache_dir / unique_name
    temp_path.write_text(primary_doc_text, encoding="utf-8")
    return temp_path


def _clean_cell_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().replace("|", "\\|")


def _html_table_to_markdown(table: Tag) -> str:
    """Convert an HTML ``<table>`` into a clean Markdown table."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [_clean_cell_text(cell.get_text(" ", strip=True)) for cell in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    # Drop columns that are completely empty across all rows (common SEC layout spacers).
    max_cols = max(len(r) for r in rows)
    padded = [r + [""] * (max_cols - len(r)) for r in rows]
    non_empty_cols = [col for col in range(max_cols) if any(r[col] for r in padded)]
    if not non_empty_cols:
        return ""

    compact = [[r[col] for col in non_empty_cols] for r in padded]
    header = compact[0]
    if len(compact) == 1 and len(header) == 1:
        return header[0]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in compact[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def parse_html_to_markdown(html: str) -> str:
    """Convert financial HTML / iXBRL into Markdown preserving tables and SEC sections."""
    if not html:
        return ""

    soup = BeautifulSoup(html, "html.parser")
    for tag in list(soup.find_all(_STRIP_TAGS)):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        name = (tag.name or "").lower()
        if name.endswith(":header") or name.endswith(":hidden") or name in {"ix:header", "ix:hidden"}:
            tag.decompose()

    blocks: list[str] = []

    def _walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                text = re.sub(r"\s+", " ", str(child)).strip()
                if text:
                    blocks.append(text)
                continue
            if not isinstance(child, Tag):
                continue
            tag_name = (child.name or "").lower()
            if tag_name == "table":
                md_table = _html_table_to_markdown(child)
                if md_table:
                    blocks.append(md_table)
                continue
            if tag_name in {"h1", "h2", "h3", "h4"}:
                text = re.sub(r"\s+", " ", child.get_text(" ", strip=True)).strip()
                if text:
                    level = int(tag_name[1])
                    blocks.append(f"{'#' * level} {text}")
                continue
            if tag_name in {"p", "li"}:
                text = re.sub(r"\s+", " ", child.get_text(" ", strip=True)).strip()
                if text:
                    if _ITEM_HEADING_PATTERN.match(text) and len(text) <= 130:
                        blocks.append(f"## {text}")
                    elif tag_name == "li":
                        blocks.append(f"- {text}")
                    else:
                        blocks.append(text)
                continue
            if child.find(["table", "h1", "h2", "h3", "h4", "p", "li"], recursive=True):
                _walk(child)
            else:
                text = re.sub(r"\s+", " ", child.get_text(" ", strip=True)).strip()
                if text:
                    if _ITEM_HEADING_PATTERN.match(text) and len(text) <= 130:
                        blocks.append(f"## {text}")
                    else:
                        blocks.append(text)

    root = soup.body if soup.body is not None else soup
    _walk(root)
    return "\n\n".join(blocks)


def parse_document(file_path: Path) -> str:
    """Parse a financial document (PDF/HTML/TXT) into Markdown text."""
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    working_file_path = file_path
    if file_path.name == "full-submission.txt":
        try:
            working_file_path = _extract_primary_doc(file_path)
        except Exception as exc:
            logger.warning("Failed to extract primary document, using original: %s", exc)

    suffix = working_file_path.suffix.lower()
    if suffix not in _SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {_SUPPORTED_EXTENSIONS}")

    if suffix in {".htm", ".html"}:
        raw_html = working_file_path.read_text(encoding="utf-8", errors="replace")
        return parse_html_to_markdown(raw_html)

    try:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(working_file_path))
        return result.document.export_to_markdown()
    except ImportError:
        logger.warning("docling not installed — falling back to plain text extraction for %s.", working_file_path.name)
        return _fallback_parse(working_file_path)
    except Exception as exc:
        logger.error("Failed to parse %s: %s", working_file_path, exc)
        raise RuntimeError(f"Document parsing failed for {working_file_path}: {exc}") from exc


def _fallback_parse(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise RuntimeError(f"Fallback parsing failed for {file_path}: {exc}") from exc


# ======================================================================
# 2. Table-Atomic Chunking with Contextual Headers
# ======================================================================

def _is_markdown_table_block(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return (
        len(lines) >= 2
        and lines[0].startswith("|")
        and lines[0].endswith("|")
        and lines[1].startswith("|")
        and "---" in lines[1]
    )


def _split_markdown_table(block: str, max_chars: int) -> list[str]:
    """Split an oversized Markdown table between rows, repeating header + separator."""
    if len(block) <= max_chars:
        return [block]

    lines = [ln for ln in block.splitlines() if ln.strip()]
    if len(lines) < 3:
        return [block]

    header_block = f"{lines[0]}\n{lines[1]}"
    chunks: list[str] = []
    current_lines = [lines[0], lines[1]]
    current_len = len(header_block)

    for row in lines[2:]:
        row_cost = len(row) + 1
        if len(current_lines) > 2 and current_len + row_cost > max_chars:
            chunks.append("\n".join(current_lines))
            current_lines = [lines[0], lines[1], row]
            current_len = len(header_block) + row_cost
        else:
            current_lines.append(row)
            current_len += row_cost

    if len(current_lines) > 2:
        chunks.append("\n".join(current_lines))
    return chunks


def _format_context_header(metadata: dict[str, Any], section: str | None = None) -> str:
    parts: list[str] = []
    if metadata.get("company_name"):
        parts.append(str(metadata["company_name"]))
    if metadata.get("ticker"):
        parts.append(str(metadata["ticker"]))
    if metadata.get("filing_type"):
        parts.append(str(metadata["filing_type"]))
    if metadata.get("fiscal_year"):
        parts.append(f"FY{metadata['fiscal_year']}")
    resolved_section = section or metadata.get("section_item")
    if resolved_section:
        parts.append(str(resolved_section))
    return f"[{' | '.join(parts)}]\n" if parts else ""


def chunk_document(
    text: str,
    metadata: dict[str, Any] | None = None,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    prepend_header: bool = True,
) -> list[Document]:
    """Split Markdown into chunks while keeping tables atomic and attaching headers."""
    if not text or not text.strip():
        logger.warning("chunk_document called with empty text — returning [].")
        return []

    base_meta = build_metadata_dict(**(metadata or {}))
    max_size = chunk_size or settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    prose_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_size,
        chunk_overlap=overlap,
        separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
    raw_chunks: list[tuple[str, str | None]] = []
    current_section: str | None = base_meta.get("section_item")

    prose_buffer: list[str] = []

    def _flush_prose() -> None:
        if not prose_buffer:
            return
        combined = "\n\n".join(prose_buffer)
        prose_buffer.clear()
        for piece in prose_splitter.split_text(combined):
            if piece.strip():
                raw_chunks.append((piece.strip(), current_section))

    for block in blocks:
        if block.startswith("#"):
            _flush_prose()
            heading_line = block.splitlines()[0].lstrip("#").strip()
            if _ITEM_HEADING_PATTERN.match(heading_line) or len(heading_line) <= 100:
                current_section = heading_line[:100]
            prose_buffer.append(block)
            continue

        if _is_markdown_table_block(block):
            _flush_prose()
            for table_chunk in _split_markdown_table(block, max_size):
                raw_chunks.append((table_chunk, current_section))
            continue

        prose_buffer.append(block)

    _flush_prose()

    total = len(raw_chunks)
    documents: list[Document] = []
    for idx, (chunk_text, section) in enumerate(raw_chunks):
        header = _format_context_header(base_meta, section) if prepend_header else ""
        page_content = f"{header}{chunk_text}" if header and not chunk_text.startswith("[") else chunk_text
        chunk_meta = {
            **base_meta,
            "chunk_index": idx,
            "total_chunks": total,
        }
        if section:
            chunk_meta["section_item"] = section
        documents.append(Document(page_content=page_content, metadata=chunk_meta))

    logger.info("Chunked document into %d table-aware pieces (size=%d, overlap=%d).", len(documents), max_size, overlap)
    return documents


# ======================================================================
# 3. Metadata extraction helpers
# ======================================================================

def _extract_metadata_from_path(file_path: Path) -> dict[str, Any]:
    parts = file_path.resolve().parts
    metadata: dict[str, Any] = {"source_file": str(file_path)}

    try:
        idx = parts.index("sec-edgar-filings")
        metadata["type"] = "sec_filing"
        metadata["trust_tier"] = "primary_filing"
        if idx + 1 < len(parts):
            metadata["ticker"] = parts[idx + 1].upper()
        if idx + 2 < len(parts):
            metadata["filing_type"] = parts[idx + 2]
        if idx + 3 < len(parts):
            metadata["accession_number"] = parts[idx + 3]
    except ValueError:
        logger.debug("Could not infer SEC metadata from path: %s", file_path)

    return metadata


def _extract_fiscal_year(text: str) -> str | None:
    match = _FISCAL_YEAR_PATTERN.search(text[:5000])
    return match.group(1) if match else None


# ======================================================================
# 4. Directory-level processing
# ======================================================================

def process_filing_directory(
    dir_path: Path,
    *,
    extra_metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    filter_boilerplate: bool = True,
) -> list[Document]:
    dir_path = Path(dir_path).resolve()
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    files = sorted(
        f for f in dir_path.rglob("*") if f.is_file() and f.suffix.lower() in _SUPPORTED_EXTENSIONS
    )
    if not files:
        logger.warning("No supported files found in %s", dir_path)
        return []

    all_documents: list[Document] = []
    for file_path in files:
        try:
            text = parse_document(file_path)
            metadata = _extract_metadata_from_path(file_path)
            fiscal_year = _extract_fiscal_year(text)
            if fiscal_year:
                metadata["fiscal_year"] = fiscal_year
            if extra_metadata:
                metadata.update(extra_metadata)

            docs = chunk_document(
                text,
                metadata=metadata,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if filter_boilerplate:
                before = len(docs)
                docs = [d for d in docs if not is_boilerplate_sec_chunk(d.page_content)]
                if before != len(docs):
                    logger.info("Filtered %d boilerplate chunk(s) from %s", before - len(docs), file_path.name)
            all_documents.extend(docs)
            logger.info("Processed %s → %d chunks", file_path.name, len(docs))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to process %s: %s", file_path, exc)

    return all_documents


def process_all_tickers(
    raw_dir: Path | None = None,
    *,
    tickers: list[str] | None = None,
    filing_types: list[str] | None = None,
) -> list[Document]:
    raw_dir = raw_dir or settings.raw_data_dir
    sec_root = raw_dir / "sec-edgar-filings"
    if not sec_root.exists():
        logger.warning("No SEC filings directory found at %s", sec_root)
        return []

    all_docs: list[Document] = []
    for ticker_dir in sorted(sec_root.iterdir()):
        if not ticker_dir.is_dir():
            continue
        if tickers and ticker_dir.name not in [t.upper() for t in tickers]:
            continue
        for type_dir in sorted(ticker_dir.iterdir()):
            if not type_dir.is_dir():
                continue
            if filing_types and type_dir.name not in filing_types:
                continue
            all_docs.extend(process_filing_directory(type_dir))
    return all_docs

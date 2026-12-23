"""Ingestion CLI for FinSight.

Processes downloaded SEC filings and uploads them to the Pinecone vector database.

Usage:
    python -m finsight.ingestion.ingest
    python -m finsight.ingestion.ingest --tickers AAPL TSLA --namespace sec_filings
"""

from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console
from rich.logging import RichHandler

from finsight.config import settings
from finsight.ingestion.document_processor import process_all_tickers
from finsight.ingestion.vector_store import ingest_documents

console = Console()
logger = logging.getLogger("finsight.ingest")


def _setup_logging(verbose: bool = False) -> None:
    """Configure structured logging with Rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=console,
                rich_tracebacks=True,
                show_path=False,
            )
        ],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("pinecone").setLevel(logging.WARNING)


def run_ingestion(
    *,
    tickers: list[str] | None = None,
    filing_types: list[str] | None = None,
    namespace: str | None = None,
    version: str = "v1",
) -> int:
    """Run the document processing and vector ingestion pipeline."""
    target_index = settings.pinecone_index_name
    target_namespace = namespace or settings.default_corpus_namespace
    console.print(
        f"[bold cyan]FinSight Ingestion Pipeline — Index: {target_index} "
        f"(Namespace: {target_namespace})[/bold cyan]\n"
    )

    console.print("[info]Processing documents from raw directory...[/info]")
    documents = process_all_tickers(
        raw_dir=settings.raw_data_dir,
        tickers=tickers,
        filing_types=filing_types,
    )

    if not documents:
        console.print(
            "[error]No documents processed. Verify that files exist in data/raw/.[/error]"
        )
        sys.exit(1)

    console.print(
        f"[success]Processed {len(documents)} document chunks successfully.[/success]"
    )

    console.print(
        f"[info]Uploading {len(documents)} chunks to Pinecone namespace '{target_namespace}'...[/info]"
    )
    try:
        total_ingested = ingest_documents(documents, namespace=target_namespace, version=version)
        console.print(
            f"[success]Ingestion complete! {total_ingested} chunks uploaded to "
            f"'{target_index}' ({target_namespace}).[/success]"
        )
        return total_ingested
    except Exception as exc:
        console.print(f"[error]Ingestion failed: {exc}[/error]")
        sys.exit(1)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process and ingest SEC filings into Pinecone Cloud.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Optional filter: ticker symbols to process (e.g. AAPL TSLA).",
    )
    parser.add_argument(
        "--filings",
        nargs="+",
        help="Optional filter: filing types to process (e.g. 10-K 10-Q).",
    )
    parser.add_argument(
        "--namespace",
        default=None,
        help=(
            "Target Pinecone namespace "
            f"(default: {settings.default_corpus_namespace})."
        ),
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="Deterministic ingestion version tag (default: v1).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    _setup_logging(verbose=args.verbose)
    run_ingestion(
        tickers=args.tickers,
        filing_types=args.filings,
        namespace=args.namespace,
        version=args.version,
    )


if __name__ == "__main__":
    main()

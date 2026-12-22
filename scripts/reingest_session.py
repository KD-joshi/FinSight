#!/usr/bin/env python3
"""Re-ingestion script for archived sessions.

Reads session chat history from SQLite checkpoints, extracts any URLs
discussed, and re-ingests them into Pinecone under the same session namespace.

Usage:
    python scripts/reingest_session.py <thread_id>
"""

from __future__ import annotations

import os
import re
import sys

from dotenv import load_dotenv

try:
    from finsight.tools.web_surfer import surf_and_ingest
except ImportError:
    surf_and_ingest = None

# Capture full http/https URLs including path, query string, and fragments,
# excluding trailing sentence/markdown punctuation.
_URL_PATTERN = re.compile(r"https?://[^\s<>\"'`\)\]]+")
_TRAILING_PUNCT = ".,;:!?)]}"


def extract_urls(text: str) -> list[str]:
    """Extract full URLs (preserving paths and query strings) from text."""
    if not text:
        return []
    urls: list[str] = []
    seen: set[str] = set()
    for match in _URL_PATTERN.findall(text):
        cleaned = match.rstrip(_TRAILING_PUNCT)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/reingest_session.py <thread_id>")
        sys.exit(1)

    thread_id = sys.argv[1]
    load_dotenv()
    db_path = "checkpoints.sqlite"

    if not os.path.exists(db_path):
        print(f"Database {db_path} not found.")
        sys.exit(1)

    try:
        from finsight.api.dependencies import get_rag_agent

        agent = get_rag_agent()
        config = {"configurable": {"thread_id": thread_id}}
        state = agent.get_state(config)

        if not state or not hasattr(state, "values") or "chat_history" not in state.values:
            print(f"No chat history found for thread {thread_id}.")
            sys.exit(0)

        messages = state.values["chat_history"]
        print(f"Found {len(messages)} messages in session {thread_id}.")

        urls_to_ingest: list[str] = []
        seen: set[str] = set()
        for msg in messages:
            content = getattr(msg, "content", "") or ""
            for url in extract_urls(str(content)):
                if url not in seen:
                    seen.add(url)
                    urls_to_ingest.append(url)

        if not urls_to_ingest:
            print("No URLs found in chat history to re-ingest.")
            print("Note: User-uploaded PDFs cannot be recovered automatically unless saved to object storage.")
            sys.exit(0)

        print(f"Found {len(urls_to_ingest)} URL(s) to re-ingest: {urls_to_ingest}")

        if surf_and_ingest:
            for url in urls_to_ingest:
                print(f"Re-ingesting {url}...")
                surf_and_ingest(url, namespace=thread_id)
            print("Re-ingestion complete!")
        else:
            print("Web surfer module not found. Cannot re-ingest automatically.")
    except Exception as exc:
        print(f"Failed to process session: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

# FinSight — Agentic RAG for Financial Research

> General financial research assistant powered by LangGraph, Pinecone Serverless, and multi-tier LLMs — with built-in SEC EDGAR filing ingestion, custom document upload, and human-in-the-loop web research.

FinSight answers broad financial research questions across equities, macro/market concepts, corporate strategy, valuation, user-uploaded PDFs/spreadsheets, live web research, and SEC filings (`10-K`, `10-Q`). It uses a Corrective RAG (CRAG) workflow in LangGraph to route queries, decompose complex comparisons, rerank candidates, verify draft answers against retrieved context, and pause for human consent before browsing the web.

## Features

- **Agentic Orchestration (LangGraph):** Routes queries (`simple`, `complex`, `out_of_domain`, `explicit_web_search`), condenses multi-turn follow-ups, plans sub-queries, reranks candidates, and verifies drafts before committing them to chat history.
- **General Finance + SEC EDGAR:** Supports broad financial research as well as dedicated SEC EDGAR downloading (`sec_downloader`) and filing ingestion (`ingest`).
- **Human-in-the-Loop Web Search:** When internal context is insufficient, the agent pauses via LangGraph `interrupt`, asks for confirmation, searches via Tavily, parses PDFs with LlamaParse, ingests chunks into Pinecone, and loops back to retrieval.
- **Multi-Tier LLM Fallback:** Automatic provider waterfall (`Groq → Gemini → Cohere`) across all internal and generation chains, including skipping unconfigured providers.
- **Session-Scoped Query Cache:** SQLite-backed revision-aware cache invalidated on document ingestion and config/prompt fingerprint changes (with Postgres/Redis migration planned for Phase 2).
- **Document Retrieval:** Currently uses **Pinecone Serverless dense vector search + local FlashRank cross-encoder reranking**. *(In-memory BM25 is present in `retriever.py` but inactive when `documents=[]`; Pinecone-native hybrid retrieval is scheduled for Phase 3.)*

## Architecture

```text
User Query → Condense → Router → [Planner] → Retriever (Pinecone Dense) → FlashRank Reranker
    → Generator (draft_generation) → Verifier (context + completeness)
        ├─ pass → Finalize (commit to chat_history + cache) → Cited Answer
        └─ fail → Rewriter loop → [HITL Consent → Tavily / LlamaParse → Pinecone]
```

## Tech Stack

| Layer | Tool |
|-------|------|
| **LLM Inference** | Groq, Google Gemini, Cohere (3-tier fallback) |
| **Embeddings** | HuggingFace (`all-MiniLM-L6-v2`, 384-d, 256-token window) |
| **Vector DB** | Pinecone Serverless |
| **Reranking** | FlashRank (local cross-encoder) |
| **Orchestration** | LangGraph + LangChain |
| **Document Parsing** | LlamaParse (uploads & web PDFs), optional `docling` extra |
| **Web Search** | Tavily API |
| **Observability** | LangSmith |
| **API Backend** | FastAPI |
| **Frontend UI** | Next.js (React, TypeScript) |

## Setup

```bash
# Create virtual environment (Python 3.12 recommended)
python3.12 -m venv .venv
source .venv/bin/activate  # Linux/Mac

# Install package in editable mode (plus eval and dev extras)
pip install -e ".[eval,dev]"

# Optional heavy local parser
# pip install -e ".[parsing]"

# Configure environment variables
cp .env.example .env
# Fill in your API keys in .env
```

## Required API Keys

1. **Groq**: https://console.groq.com
2. **Google AI Studio**: https://aistudio.google.com
3. **Cohere**: https://dashboard.cohere.com
4. **Pinecone**: https://app.pinecone.io
5. **Tavily**: https://tavily.com
6. **LlamaParse**: https://cloud.llamaindex.ai

## Quick Start

```bash
# Create Pinecone index (dimension sourced from settings.embedding_dimension = 384)
python scripts/init_pinecone.py

# Download and ingest SEC filings into the shared corpus namespace (default: sec_filings)
python -m finsight.ingestion.sec_downloader --tickers AAPL TSLA GOOGL
python -m finsight.ingestion.ingest --tickers AAPL TSLA GOOGL --namespace sec_filings

# Run the FastAPI backend
uvicorn finsight.api.main:app --reload --port 8000

# Run the interactive CLI (Pinecone + LangGraph)
python -m finsight.main --namespace sec_filings

# Run unit tests
pytest

# Evaluation scripts
python -m finsight.evaluation.generate_dataset --namespace sec_filings
python -m finsight.evaluation.langsmith_eval
```

## Evaluation Status

The committed baseline file [evaluation_results.csv](data/eval/evaluation_results.csv) currently contains **3 rows** (and [synthetic_eval_dataset.csv](data/eval/synthetic_eval_dataset.csv) contains **5 Tesla-only rows**), with incomplete RAGAS metrics:

| Metric | Measured Baseline (`evaluation_results.csv`) | Non-Null Rows | Notes |
|--------|----------------------------------------------|---------------|-------|
| **Answer Relevancy** | `0.8932` (mean) | `2 / 3` | `[0.9606, NaN, 0.8258]` |
| **Faithfulness** | `NaN` | `0 / 3` | Not yet populated |
| **Context Precision** | `NaN` | `0 / 3` | Not yet populated |

Previous README figures for Faithfulness (`98.2%`) and Context Precision (`95.5%`) were removed because they were not backed by the committed evaluation output. A versioned golden evaluation suite with `<5%` `NaN` gating, numeric exactness checks, and citation validity scoring is scheduled in Phase 6 of the reinvention plan.

## License

MIT

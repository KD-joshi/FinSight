# FinSight — Agentic RAG for Financial Research

> General financial research assistant powered by LangGraph, Pinecone Serverless, PostgreSQL, Redis/ARQ, and multi-tier LLMs — with built-in SEC EDGAR filing ingestion, XBRL facts, deterministic math, custom document uploads, and human-in-the-loop web research.

## Screenshots

*Human-in-the-loop web search consent, execution trace metadata, and revenue table with inline `[C#]` citations:*

![FinSight web search consent and revenue growth table](./assets/demo-consent-and-revenue.png)

*Structured profitability and infrastructure cost breakdowns with source-linked badges:*

![FinSight profitability and cost structure tables](./assets/demo-profitability-and-costs.jpg)

*Explicit data-gap disclosure, bottom-line assessment, and expandable sources panel:*

![FinSight data gaps, bottom-line assessment, and sources toggle](./assets/demo-assessment-and-sources.jpg)

## Features

- **Parallel Agentic Orchestration (LangGraph):** Condenses follow-ups, routes queries (`simple`, `complex`, `market_data`, `explicit_web_search`, `out_of_domain`), fans out complex comparisons in parallel with `Send()`, and runs two-stage verification (deterministic `[C#]` citation/numeric checks + context-aware LLM grading) before committing answers to chat history.
- **General Finance + SEC EDGAR:** Handles broad finance, macro, valuation, and live quote queries (`yfinance` snapshot tool) alongside dedicated SEC EDGAR downloading (`sec_downloader`), table-aware HTML/iXBRL parsing, XBRL Company Facts normalization (`sec_xbrl`), and a sandboxed AST calculator (`calculator`).
- **Real Hybrid Retrieval (Keeping 384-d Pinecone):** Combines Pinecone Serverless dense vectors (cached clients + deterministic SHA-256 IDs) with PostgreSQL `tsvector` + `GIN` lexical search via Reciprocal Rank Fusion (RRF), searching the shared read-only `sec_filings` corpus plus tenant-scoped uploads.
- **Security & Multi-Tenancy:** SSRF-safe HTTPS fetcher (blocking private/loopback/CGNAT/metadata IPs and re-validating redirects), HTML/iXBRL tag stripping, streaming upload byte caps with magic-byte validation (`PDF`/`XLSX`/`CSV`), `<untrusted_context>` prompt-injection delimiters, optional JWT/`X-API-Key` auth, server-derived `tenant:{id}:{thread}` namespaces for **both** Pinecone and LangGraph checkpoints, Redis rate limiting, and secret-redacting JSON logs.
- **Durable Async Stack:** PostgreSQL 16 (`sessions`, `session_messages`, `ingestion_jobs`, `documents`, `document_chunks`, `financial_facts`, `AsyncPostgresSaver`), Redis 7 (revision-aware cache with intent-based TTLs: 15m live / 24h web / 30d filings), and ARQ background ingestion workers (`202 Accepted` + job polling).
- **Streaming Next.js UI:** SSE live agent stage pills, progressive token streaming, Stop/disconnect cancellation, clickable `[C1]` citation badges wired to expandable `SourceCard`s, editable HITL web-search query prompt, session rename/delete, and a Document Library drawer.
- **Multi-Tier LLM Fallback with Circuit Breakers:** `Groq` (`openai/gpt-oss-120b` / `openai/gpt-oss-20b` for internal chains) → `Google Gemini` (`gemini-4-helium`) → `Cohere` (`command-a-plus-05-2026`), with content-block reasoning stripping, per-call timeouts, and consecutive-failure circuit breakers.

## Architecture

```text
User Query → Condense → Router
  ├─ out_of_domain       → Conversational Reply
  ├─ cached              → Redis Answer + Citations
  ├─ market_data         → yfinance Snapshot [C1] ──────────────────┐
  ├─ explicit_web_search → Safe Tavily/LlamaParse Ingest → Retrieve │
  ├─ simple              → Hybrid Retrieve (Pinecone + PG FTS/RRF)  │
  │                          → Thread-Safe FlashRank                │
  └─ complex             → Planner → Send() Parallel Sub-Queries    │
                             → Merge + Token Budget ────────────────┤
                                                                    ▼
                          Generate (draft) → Verify (Numeric/[C#] + LLM)
                            ├─ pass → Finalize (PG History + Redis Cache) → SSE Done
                            └─ fail → Rewriter Loop → [HITL Editable Query → Web Ingest]
```

## Quick Start (Local Dev)

```bash
# 1. Start PostgreSQL (127.0.0.1:5433) & Redis (127.0.0.1:6379)
docker compose up -d --wait

# 2. Install Python 3.12 environment via uv (CPU-only PyTorch on Linux)
uv sync --python 3.12 --extra eval --extra dev

# 3. Configure environment variables
cp .env.example .env
cp frontend/.env.example frontend/.env.local
# Fill in your API keys in .env

# 4. Initialize Pinecone (dimension sourced from settings = 384)
.venv/bin/python scripts/init_pinecone.py

# 5. Ingest SEC filings into the shared sec_filings corpus (idempotent)
.venv/bin/finsight-ingest --tickers AAPL TSLA GOOGL --namespace sec_filings --version v1

# 6. Start backend API, ARQ worker, and frontend (separate terminals)
.venv/bin/uvicorn finsight.api.main:app --reload --port 8000
.venv/bin/arq finsight.worker.WorkerSettings
npm --prefix frontend run dev
```

Or run the **entire stack in Docker** with one command:

```bash
docker compose --profile full up --build -d
```

## Verification & Evaluation

```bash
# Backend lint & tests
.venv/bin/ruff check src scripts config tests
.venv/bin/pytest -q

# Golden dataset summary / scoring with NaN & threshold gating
.venv/bin/python -m finsight.evaluation.golden_eval
.venv/bin/python -m finsight.evaluation.golden_eval --predictions path/to/preds.jsonl

# Frontend checks
npm --prefix frontend run lint
npm --prefix frontend run build
```

### Evaluation Results

Evaluated against a **1,988-chunk** Pinecone corpus (`sec_filings` namespace: latest Form 10-Ks for `AAPL`, `GOOGL`, `TSLA`, `MSFT`, `NVDA`, `JPM`, `JNJ` plus 448 web article chunks covering earnings news, `AMZN`, `META`, `Anthropic`, Fed/macro policy, industry analysis, and general finance) using a **20-case stratified subset** of the **100-case** [golden_dataset.jsonl](data/eval/golden_dataset.jsonl) across 17 categories. Generation ran with Groq (`openai/gpt-oss-120b` primary) and RAGAS scoring used an **independent judge** (Cohere `command-a-plus-05-2026`, with Gemini failover) — full per-row output is in [evaluation_results.csv](data/eval/evaluation_results.csv).

| Metric | Score | Coverage | Scope |
| --- | --- | --- | --- |
| **Answer Relevancy** | **87.8%** | `20 / 20` | RAGAS (independent judge) |
| **Faithfulness** | **82.2%** | `19 / 20` | RAGAS (independent judge) |
| **Context Precision** | **75.5%** | `20 / 20` | RAGAS (independent judge) |
| **Numeric Exactness** | **100.0%** | `15 / 15` | Deterministic (`golden_eval.py`, numeric cases) |
| **False Abstentions** | **0.0%** | `0 / 20` | Deterministic (`golden_eval.py`, answerable subset) |

- **Strongest slices:** Single-hop 10-K filings reached `91.3%` Answer Relevancy, `92.1%` Faithfulness, and `85.7%` Context Precision (`1.000` precision on `6 / 7` tickers). Industry analysis and multi-year trend queries hit `100.0%` Context Precision.
- **Full benchmark suite:** [golden_dataset.jsonl](data/eval/golden_dataset.jsonl) contains 100 versioned cases spanning 17 categories (`40` SEC 10-K, `41` web articles, `1` mixed, `6` live market/web, `12` abstention/out-of-domain/prompt-injection/edge cases). Run `python -m finsight.evaluation.evaluator` to reproduce or score additional slices.

## License

MIT

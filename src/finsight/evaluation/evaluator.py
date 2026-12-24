"""Run RAGAS evaluation with an independent judge model and NaN tracking."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset
from langchain_core.callbacks import Callbacks
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.outputs import Generation, LLMResult
from langchain_core.prompt_values import PromptValue
from ragas import evaluate
from ragas.llms.base import BaseRagasLLM
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    Faithfulness,
)
from ragas.run_config import RunConfig

from finsight.api.dependencies import get_rag_agent
from finsight.config import settings
from finsight.utils.embeddings import get_embeddings
from finsight.utils.llm_provider import extract_text_content, get_cohere_llm, get_fallback_llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("evaluator")

_FINISHED_REASONS = {"stop", "complete", "end_turn", "completed", ""}


class CleanJudgeLLM(BaseRagasLLM):
    """RAGAS LLM adapter that strips reasoning blocks and normalizes finish reasons.

    Avoids two RAGAS 0.4.x incompatibilities with reasoning chat models:
    1. ``RunnableWithFallbacks.__getattr__`` triggering ``NameError: uuid`` in ``typing.get_type_hints``.
    2. Provider-specific ``finish_reason`` values (e.g., Cohere ``COMPLETE``) and list content blocks.
    """

    def __init__(self, providers: list[tuple[str, BaseChatModel]], run_config: RunConfig | None = None) -> None:
        super().__init__(run_config=run_config or RunConfig(max_workers=1, max_retries=4, timeout=120))
        if not providers:
            raise ValueError("CleanJudgeLLM requires at least one provider.")
        self.providers = providers

    def _invoke_once(self, prompt_text: str) -> tuple[str, str]:
        last_exc: Exception | None = None
        for name, llm in self.providers:
            try:
                response = llm.invoke(prompt_text)
                text = extract_text_content(response).strip()
                if not text:
                    raise ValueError(f"{name} returned empty content after stripping reasoning blocks.")
                meta = getattr(response, "response_metadata", None) or {}
                reason = str(meta.get("finish_reason") or "").strip().lower()
                return text, reason or "stop"
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning("Judge provider '%s' failed: %s", name, exc)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("All judge providers failed.")

    def generate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 0.01,
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        prompt_text = prompt.to_string()
        gens: list[Generation] = []
        for _ in range(max(1, n)):
            text, reason = self._invoke_once(prompt_text)
            gens.append(Generation(text=text, generation_info={"finish_reason": reason}))
        return LLMResult(generations=[gens])

    async def agenerate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float | None = 0.01,
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        return await asyncio.to_thread(
            self.generate_text,
            prompt,
            n=n,
            temperature=0.01 if temperature is None else temperature,
            stop=stop,
            callbacks=callbacks,
        )

    def is_finished(self, response: LLMResult) -> bool:
        for gen_list in response.generations:
            for gen in gen_list:
                info = gen.generation_info or {}
                reason = str(info.get("finish_reason") or "").strip().lower()
                if reason not in _FINISHED_REASONS:
                    return False
        return True


def build_judge_llm(provider: str = "auto") -> tuple[CleanJudgeLLM, str]:
    """Build an independent RAGAS judge LLM (Cohere/Gemini — never primary Groq)."""
    choice = provider.lower().strip()
    candidates: list[tuple[str, Any]]
    if choice == "cohere":
        candidates = [("cohere", get_cohere_llm), ("gemini", get_fallback_llm)]
    elif choice in ("gemini", "auto"):
        candidates = [("gemini", get_fallback_llm), ("cohere", get_cohere_llm)]
    else:
        raise ValueError(f"Unsupported judge provider '{provider}'. Use 'gemini', 'cohere', or 'auto'.")

    available: list[tuple[str, BaseChatModel]] = []
    for name, factory in candidates:
        try:
            available.append((name, factory(max_tokens=8192)))
        except ValueError:
            continue

    if not available:
        raise RuntimeError(
            "No independent judge provider configured (set GOOGLE_API_KEY or COHERE_API_KEY)."
        )

    label = "->".join(name for name, _ in available)
    return CleanJudgeLLM(available), label


def load_eval_rows(
    dataset_path: Path,
    *,
    limit: int | None = None,
    require_reference: bool = False,
) -> list[dict[str, Any]]:
    """Load evaluation rows from either ``.jsonl`` or ``.csv``."""
    suffix = dataset_path.suffix.lower()
    rows: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            ref = str(item.get("reference") or item.get("ground_truth") or "").strip()
            if require_reference and not ref:
                continue
            rows.append(
                {
                    "id": item.get("id", f"row_{len(rows) + 1}"),
                    "category": item.get("category", "uncategorized"),
                    "question": str(item["question"]),
                    "reference": ref,
                    "expected_route": item.get("expected_route"),
                    "expected_numbers": item.get("expected_numbers", []),
                    "expected_abstention": bool(item.get("expected_abstention", False)),
                }
            )
    elif suffix == ".csv":
        df = pd.read_csv(dataset_path)
        for idx, row in df.iterrows():
            ref = str(row["ground_truth"]).strip() if "ground_truth" in df.columns and pd.notna(row["ground_truth"]) else ""
            if require_reference and not ref:
                continue
            rows.append(
                {
                    "id": f"csv_{idx + 1}",
                    "category": "synthetic_csv",
                    "question": str(row["question"]),
                    "reference": ref,
                }
            )
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .jsonl or .csv.")

    return rows[:limit] if limit is not None else rows


def _collect_agent_predictions(
    rows: list[dict[str, Any]],
    *,
    namespace: str,
    allow_web_fallback: bool = False,
    save_path: Path | None = None,
) -> list[dict[str, Any]]:
    agent_graph = get_rag_agent()
    predictions: list[dict[str, Any]] = []

    logger.info(
        "Running agent on %d questions (namespace=%s, allow_web_fallback=%s)...",
        len(rows),
        namespace,
        allow_web_fallback,
    )
    for idx, row in enumerate(rows):
        question = row["question"]
        eval_thread_id = f"eval_thread_{idx}_{uuid.uuid4()}"
        logger.info("[%d/%d] (%s) %s", idx + 1, len(rows), row.get("id"), question)

        initial_state: dict[str, Any] = {
            "question": question,
            "session_id": namespace,
            "max_retries": 1,
            "chat_history": [HumanMessage(content=question)],
        }
        if not allow_web_fallback:
            # Measure corpus retrieval honestly without mutating Pinecone during eval.
            initial_state["web_search_attempted"] = True

        try:
            result = agent_graph.invoke(
                initial_state,
                config={
                    "configurable": {
                        "thread_id": eval_thread_id,
                        "skip_human_consent": allow_web_fallback,
                        "disable_web_search": not allow_web_fallback,
                        "disable_cache": True,
                    }
                },
            )
            docs = result.get("documents", []) or []
            pred = {
                "id": row.get("id"),
                "category": row.get("category"),
                "question": question,
                "reference": row.get("reference", ""),
                "answer": str(result.get("generation", "No answer generated.")),
                "retrieved_contexts": [doc.page_content for doc in docs],
                "citations": list(result.get("citations", []) or []),
                "route": result.get("route", "unknown"),
                "web_search_used": bool(result.get("web_search_used", False)),
                "sources": [doc.metadata.get("source", "") for doc in docs],
            }
        except Exception as exc:
            logger.error("Agent failed on question %d: %s", idx + 1, exc)
            pred = {
                "id": row.get("id"),
                "category": row.get("category"),
                "question": question,
                "reference": row.get("reference", ""),
                "answer": "Error generating answer.",
                "retrieved_contexts": [],
                "citations": [],
                "route": "error",
                "sources": [],
                "error": str(exc),
            }
        predictions.append(pred)
        if save_path is not None:
            with save_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(pred, ensure_ascii=False) + "\n")

    return predictions


def _score_with_ragas(
    predictions: list[dict[str, Any]],
    *,
    judge_provider: str,
    max_workers: int = 2,
    out_path: Path,
) -> dict[str, Any]:
    judge_llm, judge_label = build_judge_llm(judge_provider)
    embeddings = get_embeddings()
    logger.info("Starting RAGAS evaluation with independent judge=%s (max_workers=%d)...", judge_label, max_workers)

    eval_df = pd.DataFrame(
        {
            "user_input": [p["question"] for p in predictions],
            "retrieved_contexts": [p.get("retrieved_contexts", []) for p in predictions],
            "response": [p.get("answer", "") for p in predictions],
            "reference": [p.get("reference", "") for p in predictions],
        }
    )
    dataset = Dataset.from_pandas(eval_df)
    run_config = RunConfig(max_workers=max_workers, max_retries=5, max_wait=30, timeout=180)
    judge_llm.set_run_config(run_config)

    has_references = any(bool(p.get("reference", "").strip()) for p in predictions)
    metrics = [Faithfulness(), AnswerRelevancy()]
    if has_references:
        metrics.append(ContextPrecision())

    result = evaluate(
        dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )

    results_df = result.to_pandas()
    results_df["id"] = [p.get("id", "") for p in predictions]
    results_df["category"] = [p.get("category", "") for p in predictions]
    results_df["route"] = [p.get("route", "") for p in predictions]
    results_df["citations_count"] = [len(p.get("citations", [])) for p in predictions]
    results_df["judge_model"] = judge_label
    results_df.to_csv(out_path, index=False)

    summary: dict[str, Any] = {
        "rows": len(results_df),
        "judge": judge_label,
        "output_csv": str(out_path),
        "metrics": {},
    }
    logger.info("Evaluation complete! Results saved to %s", out_path)
    logger.info("Aggregate Scores (judge=%s):", judge_label)
    for metric_name in ("answer_relevancy", "faithfulness", "context_precision"):
        if metric_name not in results_df.columns:
            continue
        series = pd.to_numeric(results_df[metric_name], errors="coerce")
        non_null = int(series.notna().sum())
        mean_val = float(series.mean()) if non_null else float("nan")
        nan_rate = 1.0 - (non_null / len(results_df)) if len(results_df) else 1.0
        summary["metrics"][metric_name] = {
            "mean": round(mean_val, 4) if math.isfinite(mean_val) else None,
            "non_null": non_null,
            "total": len(results_df),
            "nan_rate": round(nan_rate, 4),
        }
        if math.isnan(mean_val):
            logger.info("- %s: NaN (%d/%d non-null)", metric_name, non_null, len(results_df))
        else:
            logger.info("- %s: %.4f (%d/%d non-null, NaN=%.1f%%)", metric_name, mean_val, non_null, len(results_df), nan_rate * 100)
    return summary


def run_evaluation(
    *,
    dataset_path: Path | None = None,
    namespace: str | None = None,
    judge_provider: str = "auto",
    limit: int | None = None,
    require_reference: bool = False,
    allow_web_fallback: bool = False,
    max_workers: int = 2,
    out_path: Path | None = None,
    predictions_out: Path | None = None,
    predictions_in: Path | None = None,
) -> dict[str, Any]:
    eval_path = dataset_path or (settings.project_root / "data" / "eval" / "synthetic_eval_dataset.csv")
    output_csv = out_path or (settings.project_root / "data" / "eval" / "evaluation_results.csv")
    target_namespace = namespace or settings.default_corpus_namespace

    if predictions_in is not None:
        predictions = [
            json.loads(line)
            for line in predictions_in.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if limit is not None:
            predictions = predictions[:limit]
    else:
        if not eval_path.exists():
            raise FileNotFoundError(f"Dataset not found at {eval_path}.")
        rows = load_eval_rows(eval_path, limit=limit, require_reference=require_reference)
        if not rows:
            raise ValueError(f"No evaluation rows loaded from {eval_path}.")
        if predictions_out is not None and predictions_out.exists():
            predictions_out.unlink()
        predictions = _collect_agent_predictions(
            rows,
            namespace=target_namespace,
            allow_web_fallback=allow_web_fallback,
            save_path=predictions_out,
        )

    return _score_with_ragas(
        predictions,
        judge_provider=judge_provider,
        max_workers=max_workers,
        out_path=output_csv,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FinSight RAGAS evaluation with an independent judge model.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to .jsonl or .csv eval dataset.")
    parser.add_argument("--namespace", default=None, help="Pinecone namespace to evaluate against.")
    parser.add_argument("--judge", default="auto", choices=["auto", "gemini", "cohere"], help="Independent judge LLM provider.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max rows to evaluate.")
    parser.add_argument("--require-reference", action="store_true", help="Only evaluate rows with non-empty reference ground truth.")
    parser.add_argument("--allow-web-fallback", action="store_true", help="Allow live web search during evaluation.")
    parser.add_argument("--max-workers", type=int, default=2, help="Max concurrent RAGAS judge calls.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path.")
    parser.add_argument("--predictions-out", type=Path, default=None, help="Save raw agent predictions JSONL incrementally.")
    parser.add_argument("--predictions-in", type=Path, default=None, help="Score an existing predictions JSONL without re-running the agent.")
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    summary = run_evaluation(
        dataset_path=args.dataset,
        namespace=args.namespace,
        judge_provider=args.judge,
        limit=args.limit,
        require_reference=args.require_reference,
        allow_web_fallback=args.allow_web_fallback,
        max_workers=args.max_workers,
        out_path=args.output,
        predictions_out=args.predictions_out,
        predictions_in=args.predictions_in,
    )
    print(json.dumps(summary, indent=2))

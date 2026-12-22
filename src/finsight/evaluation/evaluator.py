"""Run RAGAS evaluation on the generated synthetic dataset."""

from __future__ import annotations

import logging
import math
import uuid

import pandas as pd
from datasets import Dataset
from langchain_core.messages import HumanMessage
from ragas import evaluate
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    Faithfulness,
)

from finsight.api.dependencies import get_rag_agent
from finsight.config import settings
from finsight.utils.embeddings import get_embeddings
from finsight.utils.llm_provider import get_llm_with_fallback

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("evaluator")


def run_evaluation(*, namespace: str | None = None) -> None:
    eval_dataset_path = settings.project_root / "data" / "eval" / "synthetic_eval_dataset.csv"
    if not eval_dataset_path.exists():
        logger.error("Dataset not found at %s. Run generate_dataset.py first.", eval_dataset_path)
        return

    target_namespace = namespace or settings.default_corpus_namespace
    logger.info("Loading test dataset...")
    df = pd.read_csv(eval_dataset_path)

    logger.info("Initializing agent and judge models...")
    judge_llm = get_llm_with_fallback()
    embeddings = get_embeddings()
    agent_graph = get_rag_agent()

    responses: list[str] = []
    contexts_list: list[list[str]] = []

    logger.info("Running agent on %d questions (namespace=%s)...", len(df), target_namespace)
    for idx, row in df.iterrows():
        question = str(row["question"])
        eval_thread_id = f"eval_thread_{idx}_{uuid.uuid4()}"
        logger.info("[%d/%d] Asking: %s", idx + 1, len(df), question)

        try:
            result = agent_graph.invoke(
                {
                    "question": question,
                    "session_id": target_namespace,
                    "max_retries": 1,
                    "chat_history": [HumanMessage(content=question)],
                },
                config={
                    "configurable": {
                        "thread_id": eval_thread_id,
                        "skip_human_consent": True,
                    }
                },
            )
            responses.append(result.get("generation", "No answer generated."))
            docs = result.get("documents", [])
            contexts_list.append([doc.page_content for doc in docs])
        except Exception as exc:
            logger.error("Agent failed on question %d: %s", idx + 1, exc)
            responses.append("Error generating answer.")
            contexts_list.append([])

    eval_df = pd.DataFrame({
        "user_input": df["question"].astype(str),
        "retrieved_contexts": contexts_list,
        "response": responses,
        "reference": df["ground_truth"].astype(str) if "ground_truth" in df.columns else "",
    })

    dataset = Dataset.from_pandas(eval_df)
    logger.info("Starting RAGAS evaluation...")

    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
        ],
        llm=judge_llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    results_df = result.to_pandas()
    out_path = eval_dataset_path.parent / "evaluation_results.csv"
    results_df.to_csv(out_path, index=False)

    logger.info("Evaluation complete! Results saved to %s", out_path)
    logger.info("Aggregate Scores:")
    for metric_name in ("answer_relevancy", "faithfulness", "context_precision"):
        if metric_name not in results_df.columns:
            continue
        series = pd.to_numeric(results_df[metric_name], errors="coerce")
        non_null = int(series.notna().sum())
        mean_val = float(series.mean()) if non_null else float("nan")
        if math.isnan(mean_val):
            logger.info("- %s: NaN (%d/%d non-null)", metric_name, non_null, len(results_df))
        else:
            logger.info("- %s: %.4f (%d/%d non-null)", metric_name, mean_val, non_null, len(results_df))


if __name__ == "__main__":
    run_evaluation()

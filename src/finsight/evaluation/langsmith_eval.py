"""Run LangSmith evaluation on the generated synthetic dataset."""

from __future__ import annotations

import logging
import uuid
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langsmith import Client, evaluate
from langsmith.evaluation import EvaluationResult, run_evaluator

from finsight.api.dependencies import get_rag_agent
from finsight.config import settings

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("langsmith_eval")


def predict(inputs: dict[str, Any], *, namespace: str | None = None) -> dict[str, Any]:
    """Target function wrapping the LangGraph agent with an isolated thread per example."""
    question = inputs["question"]
    agent_graph = get_rag_agent()
    eval_thread_id = f"langsmith_eval_{uuid.uuid4()}"
    target_namespace = namespace or settings.default_corpus_namespace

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

    return {
        "generation": result.get("generation", "No answer generated."),
        "documents": [doc.page_content for doc in result.get("documents", [])],
        "route": result.get("route", "unknown"),
        "thread_id": eval_thread_id,
    }


@run_evaluator
def answer_length_evaluator(run, example) -> EvaluationResult:
    """Basic evaluator checking that a substantive answer was generated."""
    prediction = run.outputs.get("generation", "")
    score = 1.0 if len(prediction) > 20 else 0.0
    return EvaluationResult(key="has_answer", score=score)


@run_evaluator
def document_retrieval_evaluator(run, example) -> EvaluationResult:
    """Check whether the agent retrieved at least one context chunk."""
    docs = run.outputs.get("documents", [])
    score = 1.0 if len(docs) > 0 else 0.0
    return EvaluationResult(key="has_context", score=score)


def run_evaluation(dataset_name: str = "FinSight Golden Dataset") -> None:
    import json

    eval_dataset_path = settings.project_root / "data" / "eval" / "golden_dataset.jsonl"
    if not eval_dataset_path.exists():
        logger.error("Dataset not found at %s", eval_dataset_path)
        return

    client = Client()
    logger.info("Loading test dataset from %s...", eval_dataset_path)
    if eval_dataset_path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in eval_dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        rows = pd.read_csv(eval_dataset_path).to_dict(orient="records")

    logger.info("Checking dataset '%s' in LangSmith...", dataset_name)
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
        logger.info("Found existing dataset.")
    except Exception:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Golden dataset for evaluating FinSight RAG agent",
        )
        inputs = [{"question": row["question"]} for row in rows]
        outputs = [
            {"ground_truth": row.get("reference") or row.get("ground_truth", "")}
            for row in rows
        ]
        client.create_examples(
            inputs=inputs,
            outputs=outputs,
            dataset_id=dataset.id,
        )
        logger.info("Created new dataset and uploaded %d examples.", len(inputs))

    logger.info("Starting LangSmith evaluation...")
    evaluate(
        predict,
        data=dataset_name,
        evaluators=[answer_length_evaluator, document_retrieval_evaluator],
        experiment_prefix="finsight-agent-eval",
        max_concurrency=2,
    )
    logger.info("Evaluation complete! View results at https://smith.langchain.com")


if __name__ == "__main__":
    run_evaluation("FinSight Golden Dataset")

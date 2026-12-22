"""Generate a synthetic evaluation dataset from Pinecone document chunks.

Uses Pinecone's ``list()`` and ``fetch()`` APIs (rather than a degenerate
zero vector similarity query) to sample real ingested chunks and generate
diverse financial Q&A pairs.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import pandas as pd
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pinecone import Pinecone

from finsight.config import settings
from finsight.utils.llm_provider import get_llm_with_fallback

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("eval_dataset_gen")

_FETCH_BATCH_SIZE = 100


def fetch_sample_documents(
    limit: int = 50,
    *,
    namespace: str | None = None,
    index: Any | None = None,
) -> list[Document]:
    """Sample documents from Pinecone using ``list()`` + ``fetch()``."""
    target_namespace = namespace or settings.default_corpus_namespace
    logger.info(
        "Connecting to Pinecone namespace '%s' to fetch up to %d sample documents...",
        target_namespace,
        limit,
    )

    if index is None:
        if not settings.has_pinecone_config():
            raise ValueError("PINECONE_API_KEY is not configured.")
        pc = Pinecone(api_key=settings.pinecone_api_key)
        index = pc.Index(settings.pinecone_index_name)

    vector_ids: list[str] = []
    for page in index.list(namespace=target_namespace, limit=limit):
        if isinstance(page, str):
            vector_ids.append(page)
        else:
            vector_ids.extend(list(page))
        if len(vector_ids) >= limit:
            vector_ids = vector_ids[:limit]
            break

    if not vector_ids:
        logger.warning("No vector IDs found in namespace '%s'.", target_namespace)
        return []

    documents: list[Document] = []
    for start in range(0, len(vector_ids), _FETCH_BATCH_SIZE):
        batch_ids = vector_ids[start : start + _FETCH_BATCH_SIZE]
        fetched = index.fetch(ids=batch_ids, namespace=target_namespace)
        vectors = getattr(fetched, "vectors", None) or (
            fetched.get("vectors", {}) if isinstance(fetched, dict) else {}
        )
        for vec_id, vec_data in vectors.items():
            metadata = dict(
                getattr(vec_data, "metadata", None)
                or (vec_data.get("metadata", {}) if isinstance(vec_data, dict) else {})
            )
            page_content = str(metadata.get("text") or metadata.get("page_content") or "")
            if len(page_content) < 300:
                continue
            metadata.setdefault("vector_id", vec_id)
            documents.append(Document(page_content=page_content, metadata=metadata))

    logger.info("Fetched %d valid documents for generation.", len(documents))
    return documents


def generate_dataset(num_questions: int = 20, *, namespace: str | None = None) -> None:
    """Generate and persist a synthetic evaluation CSV dataset."""
    docs = fetch_sample_documents(limit=max(num_questions * 3, 50), namespace=namespace)
    if not docs:
        logger.error("No documents fetched. Aborting.")
        return

    logger.info("Initializing LLM for question generation...")
    llm = get_llm_with_fallback()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert financial analyst. Read the following financial document extract "
            "and generate ONE complex, realistic question that an investor or analyst might ask, "
            "answerable strictly using this text.\n\n"
            "Vary the question type across:\n"
            "- Numerical extractions (exact figures, periods, units)\n"
            "- Risk assessments\n"
            "- Strategic implications\n"
            "- Comparative analysis (when multiple periods or entities appear)\n\n"
            "Respond in JSON format with exactly two keys: 'question' and 'ground_truth'.",
        ),
        ("human", "Context:\n{context}"),
    ])

    chain = prompt | llm | JsonOutputParser()
    dataset: list[dict[str, str]] = []

    logger.info("Generating %d synthetic test questions...", num_questions)
    for i, doc in enumerate(docs[:num_questions]):
        try:
            result = chain.invoke({"context": doc.page_content})
            dataset.append({
                "question": result["question"],
                "ground_truth": result["ground_truth"],
                "context": doc.page_content,
                "metadata": json.dumps(doc.metadata),
            })
            logger.info("Generated question %d/%d", i + 1, num_questions)
        except Exception as exc:
            logger.warning("Failed to generate for doc %d: %s", i, exc)

    eval_dir = settings.project_root / "data" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / "synthetic_eval_dataset.csv"

    df = pd.DataFrame(dataset)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d synthetic questions to %s", len(df), out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic FinSight evaluation dataset.")
    parser.add_argument("--num", type=int, default=20, help="Number of questions to generate.")
    parser.add_argument(
        "--namespace",
        default=settings.default_corpus_namespace,
        help=f"Pinecone namespace to sample (default: {settings.default_corpus_namespace}).",
    )
    args = parser.parse_args()
    generate_dataset(num_questions=args.num, namespace=args.namespace)

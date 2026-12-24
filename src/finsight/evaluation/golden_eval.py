"""Deterministic golden evaluation harness with NaN and quality-threshold gating."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from finsight.config import settings
from finsight.rag.verifier import (
    _parse_scaled_numbers,
    _values_match,
    normalize_citation_tags,
)

_CITATION_RE = re.compile(r"\[C(\d+)\]")
_ABSTAIN_PHRASES = (
    "don't have enough information",
    "do not have enough information",
    "not enough information",
    "cannot verify",
    "not found in the",
    "unable to find",
    "outside my domain",
    "not present in the",
)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "numeric_exactness": 0.90,
    "citation_validity": 0.95,
    "abstention_f1": 0.85,
    "route_accuracy": 0.85,
}


def load_golden_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    """Load JSONL golden evaluation cases."""
    dataset_path = path or (settings.project_root / "data" / "eval" / "golden_dataset.jsonl")
    cases: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cases.append(json.loads(stripped))
    return cases


def _looks_like_abstention(text: str) -> bool:
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in _ABSTAIN_PHRASES)


def score_case(case: dict[str, Any], prediction: dict[str, Any]) -> dict[str, float | None]:
    """Score one golden case deterministically without LLM self-preference bias."""
    answer = normalize_citation_tags(str(prediction.get("answer") or ""))
    citations = prediction.get("citations") or []
    valid_ids = {c.get("citation_id") for c in citations if isinstance(c, dict)}
    route = prediction.get("route")

    # 1. Citation validity (% of [C#] tags resolving to returned citation records)
    refs = [f"C{n}" for n in _CITATION_RE.findall(answer)]
    if refs:
        cit_score: float | None = sum(1 for r in refs if r in valid_ids) / len(refs)
    elif case.get("expected_abstention") or case.get("expected_route") == "out_of_domain":
        cit_score = 1.0
    else:
        cit_score = 0.0

    # 2. Numeric exactness against expected_numbers (with cross-unit tolerance)
    expected_nums = case.get("expected_numbers") or []
    if expected_nums:
        answer_vals = _parse_scaled_numbers(answer, include_bare_small=True)
        matched = 0
        for raw_expected in expected_nums:
            parsed_exp = _parse_scaled_numbers(str(raw_expected), include_bare_small=True)
            if not parsed_exp:
                continue
            _, exp_val, exp_pct = parsed_exp[0]
            if _values_match(exp_val, exp_pct, [(v, p) for _, v, p in answer_vals], rel_tol=0.02):
                matched += 1
        num_score: float | None = matched / len(expected_nums)
    else:
        num_score = None

    # 3. Route accuracy
    expected_route = case.get("expected_route")
    route_score: float | None = None
    if expected_route:
        allowed = expected_route if isinstance(expected_route, list) else [expected_route]
        route_score = 1.0 if route in allowed else 0.0

    # 4. Abstention prediction flag (used for global F1)
    abstained = 1.0 if _looks_like_abstention(answer) else 0.0
    should_abstain = 1.0 if case.get("expected_abstention") else 0.0

    return {
        "citation_validity": cit_score,
        "numeric_exactness": num_score,
        "route_accuracy": route_score,
        "abstained": abstained,
        "should_abstain": should_abstain,
    }


def evaluate_predictions(
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    max_nan_rate: float = 0.05,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate deterministic metrics and enforce NaN & quality-threshold gates."""
    if len(cases) != len(predictions):
        raise ValueError("cases and predictions must have the same length.")

    rows = [score_case(c, p) for c, p in zip(cases, predictions, strict=True)]

    def _mean(key: str) -> tuple[float, float]:
        applicable = [r[key] for r in rows if r[key] is not None]
        if not applicable:
            return float("nan"), 1.0
        finite = [float(v) for v in applicable if v is not None and math.isfinite(float(v))]
        nan_rate = 1.0 - (len(finite) / len(applicable))
        return (sum(finite) / len(finite) if finite else float("nan")), nan_rate

    cit_mean, cit_nan = _mean("citation_validity")
    num_mean, num_nan = _mean("numeric_exactness")
    route_mean, route_nan = _mean("route_accuracy")

    tp = sum(1 for r in rows if r["abstained"] == 1.0 and r["should_abstain"] == 1.0)
    fp = sum(1 for r in rows if r["abstained"] == 1.0 and r["should_abstain"] == 0.0)
    fn = sum(1 for r in rows if r["abstained"] == 0.0 and r["should_abstain"] == 1.0)
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    abstention_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    metrics = {
        "citation_validity": round(cit_mean, 4) if math.isfinite(cit_mean) else float("nan"),
        "numeric_exactness": round(num_mean, 4) if math.isfinite(num_mean) else float("nan"),
        "route_accuracy": round(route_mean, 4) if math.isfinite(route_mean) else float("nan"),
        "abstention_f1": round(abstention_f1, 4),
    }
    nan_rates = {
        "citation_validity": round(cit_nan, 4),
        "numeric_exactness": round(num_nan, 4),
        "route_accuracy": round(route_nan, 4),
        "abstention_f1": 0.0,
    }

    active_thresholds = thresholds or DEFAULT_THRESHOLDS
    failures: list[str] = []
    for name, min_val in active_thresholds.items():
        if nan_rates.get(name, 0.0) > max_nan_rate:
            failures.append(f"{name} NaN rate {nan_rates[name]:.2%} exceeds {max_nan_rate:.2%}")
            continue
        val = metrics.get(name, float("nan"))
        if not math.isfinite(val) or val < min_val:
            failures.append(f"{name}={val} below threshold {min_val}")

    return {
        "count": len(cases),
        "metrics": metrics,
        "nan_rates": nan_rates,
        "passed": len(failures) == 0,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate golden dataset or score prediction JSONL.")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--max-nan-rate", type=float, default=0.05)
    args = parser.parse_args()

    cases = load_golden_dataset(args.dataset)
    if args.predictions is None:
        categories: dict[str, int] = {}
        for c in cases:
            cat = str(c.get("category", "uncategorized"))
            categories[cat] = categories.get(cat, 0) + 1
        print(json.dumps({"cases": len(cases), "categories": categories}, indent=2))
        return

    preds = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = evaluate_predictions(cases, preds, max_nan_rate=args.max_nan_rate)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Tests for structured JSON logging secret redaction and golden eval gating."""

from __future__ import annotations

import json
import logging

from finsight.evaluation.golden_eval import evaluate_predictions, load_golden_dataset
from finsight.utils.logging import JsonLogFormatter, redact_secrets, request_id_var, tenant_id_var


def test_redact_secrets_masks_keys_and_tokens():
    raw = (
        "groq=gsk_1234567890abcdefghijklmnop "
        "google=AIzaSyA1234567890abcdefghijklmno "
        "pc=pcsk_1234567890abcdefghijklmnop "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc "
        "api_key=supersecretvalue123"
    )
    redacted = redact_secrets(raw)
    assert "gsk_" not in redacted
    assert "AIzaSy" not in redacted
    assert "pcsk_" not in redacted
    assert "eyJhbGciOi" not in redacted
    assert "supersecretvalue123" not in redacted
    assert "[REDACTED_GROQ_KEY]" in redacted
    assert "[REDACTED_GOOGLE_KEY]" in redacted
    assert "[REDACTED_PINECONE_KEY]" in redacted


def test_json_log_formatter_includes_context_and_redacts():
    req_tok = request_id_var.set("req-123")
    ten_tok = tenant_id_var.set("tenant-a")
    try:
        formatter = JsonLogFormatter()
        record = logging.LogRecord(
            name="finsight.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Calling with gsk_1234567890abcdefghijklmnop",
            args=(),
            exc_info=None,
        )
        payload = json.loads(formatter.format(record))
        assert payload["request_id"] == "req-123"
        assert payload["tenant_id"] == "tenant-a"
        assert "gsk_" not in payload["message"]
        assert payload["level"] == "INFO"
    finally:
        request_id_var.reset(req_tok)
        tenant_id_var.reset(ten_tok)


def test_golden_dataset_loads_all_categories():
    cases = load_golden_dataset()
    assert len(cases) >= 100
    categories = {c["category"] for c in cases}
    for required in (
        "single_hop_filing",
        "multi_year_trend",
        "cross_company_comp",
        "table_extraction",
        "general_finance",
        "live_market_data",
        "abstention",
        "out_of_domain",
        "prompt_injection",
    ):
        assert required in categories


def test_evaluate_predictions_passes_and_catches_thresholds():
    cases = [
        {
            "id": "1",
            "expected_route": ["simple"],
            "expected_numbers": ["$383,285 million"],
            "expected_abstention": False,
        },
        {
            "id": "2",
            "expected_route": ["simple"],
            "expected_numbers": [],
            "expected_abstention": True,
        },
    ]
    good_preds = [
        {
            "answer": "Apple earned $383.285 billion in FY2023 [C1].",
            "citations": [{"citation_id": "C1"}],
            "route": "simple",
        },
        {
            "answer": "Based on the available documents, I don't have enough information to answer.",
            "citations": [],
            "route": "simple",
        },
    ]
    report_ok = evaluate_predictions(cases, good_preds)
    assert report_ok["passed"] is True
    assert report_ok["metrics"]["numeric_exactness"] == 1.0
    assert report_ok["metrics"]["citation_validity"] == 1.0
    assert report_ok["metrics"]["abstention_f1"] == 1.0

    bad_preds = [
        {
            "answer": "Apple earned $999 billion [C9].",
            "citations": [{"citation_id": "C1"}],
            "route": "complex",
        },
        {
            "answer": "Sure, CEO salary was $50 million.",
            "citations": [],
            "route": "simple",
        },
    ]
    report_bad = evaluate_predictions(cases, bad_preds)
    assert report_bad["passed"] is False
    assert len(report_bad["failures"]) >= 3

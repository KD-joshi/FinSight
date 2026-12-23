"""Tests for SEC EDGAR XBRL normalization and yfinance market data tool."""

from __future__ import annotations

import pandas as pd

from finsight.tools.market_data import get_market_snapshot, get_price_history_summary
from finsight.tools.sec_xbrl import extract_canonical_facts, resolve_cik


def test_resolve_cik_by_ticker_and_company_name():
    tmap = {
        "AAPL": {"cik": "0000320193", "company_name": "Apple Inc."},
        "MSFT": {"cik": "0000789019", "company_name": "MICROSOFT CORP"},
    }
    assert resolve_cik("aapl", ticker_map=tmap) == ("AAPL", "0000320193", "Apple Inc.")
    assert resolve_cik("microsoft", ticker_map=tmap) == ("MSFT", "0000789019", "MICROSOFT CORP")
    assert resolve_cik("NOPE", ticker_map=tmap) is None


def test_extract_canonical_facts_prefers_latest_filing_and_flags_restatement():
    payload = {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "val": 383000000000,
                                "fy": 2023,
                                "fp": "FY",
                                "end": "2023-09-30",
                                "filed": "2023-11-03",
                                "form": "10-K",
                                "accn": "0001",
                            },
                            {
                                "val": 383285000000,
                                "fy": 2023,
                                "fp": "FY",
                                "end": "2023-09-30",
                                "filed": "2024-11-01",
                                "form": "10-K/A",
                                "accn": "0002",
                            },
                        ]
                    }
                }
            }
        },
    }
    facts = extract_canonical_facts(payload, ticker="AAPL")
    assert len(facts) == 1
    assert facts[0]["value"] == 383285000000.0
    assert facts[0]["is_restated"] is True
    assert facts[0]["cik"] == "0000320193"


def test_market_snapshot_and_history_summary():
    class FakeTicker:
        info = {
            "longName": "Apple Inc.",
            "currency": "USD",
            "currentPrice": 220.0,
            "previousClose": 200.0,
            "marketCap": 3_300_000_000_000,
            "trailingPE": 32.5,
            "sector": "Technology",
        }

        def history(self, period="1y"):
            return pd.DataFrame({"Close": [100.0, 125.0, 150.0]})

    snap = get_market_snapshot("$aapl", ticker_factory=lambda _: FakeTicker())
    assert snap is not None
    assert snap.ticker == "AAPL"
    assert snap.day_change_pct == 10.0

    hist = get_price_history_summary("AAPL", period="6mo", ticker_factory=lambda _: FakeTicker())
    assert hist is not None
    assert hist["period_return_pct"] == 50.0
    assert hist["high"] == 150.0

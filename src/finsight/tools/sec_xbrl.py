"""SEC EDGAR XBRL Company Facts loader and normalizer."""

from __future__ import annotations

import json
import logging
from typing import Any

from finsight.config import settings
from finsight.tools.safe_http import safe_fetch

logger = logging.getLogger(__name__)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# Canonical FinSight metric -> ordered list of US-GAAP XBRL tags to prefer.
CANONICAL_XBRL_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "TotalRevenuesAndOtherIncome",
    ),
    "net_income": ("NetIncomeLoss",),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "diluted_eps": ("EarningsPerShareDiluted",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "total_debt": ("LongTermDebtAndCapitalLeaseObligations", "LongTermDebt"),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "shareholders_equity": ("StockholdersEquity",),
}

_ALLOWED_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}


def _ticker_cache_path():
    return settings.cache_dir / "sec_company_tickers.json"


def load_ticker_to_cik_map(*, force_refresh: bool = False) -> dict[str, dict[str, str]]:
    """Return mapping ``TICKER -> {"cik": "0000320193", "company_name": "..."}``."""
    cache_path = _ticker_cache_path()
    raw: dict[str, Any]
    if cache_path.exists() and not force_refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        resp = safe_fetch(
            _TICKERS_URL,
            headers={"User-Agent": settings.sec_user_agent},
            timeout=15.0,
            max_bytes=15 * 1024 * 1024,
        )
        raw = json.loads(resp.content.decode("utf-8"))
        cache_path.write_text(json.dumps(raw), encoding="utf-8")

    mapping: dict[str, dict[str, str]] = {}
    for entry in raw.values():
        ticker = str(entry.get("ticker", "")).strip().upper()
        cik_num = entry.get("cik_str")
        title = str(entry.get("title", "")).strip()
        if ticker and cik_num is not None:
            mapping[ticker] = {
                "cik": str(int(cik_num)).zfill(10),
                "company_name": title,
            }
    return mapping


def resolve_cik(ticker_or_name: str, *, ticker_map: dict[str, dict[str, str]] | None = None) -> tuple[str, str, str] | None:
    """Resolve ticker or company name to ``(ticker, cik_10digit, company_name)``."""
    lookup = ticker_map if ticker_map is not None else load_ticker_to_cik_map()
    cleaned = ticker_or_name.strip().upper().lstrip("$")
    if cleaned in lookup:
        info = lookup[cleaned]
        return cleaned, info["cik"], info["company_name"]

    lowered = ticker_or_name.strip().lower()
    for ticker, info in lookup.items():
        if info["company_name"].lower() == lowered or lowered in info["company_name"].lower():
            return ticker, info["cik"], info["company_name"]
    return None


def extract_canonical_facts(
    company_facts_json: dict[str, Any],
    *,
    ticker: str,
    cik: str | None = None,
    company_name: str | None = None,
    metrics: dict[str, tuple[str, ...]] | None = None,
) -> list[dict[str, Any]]:
    """Normalize SEC XBRL ``companyfacts`` JSON into deduplicated structured rows.

    When multiple filings report the same ``(metric_name, fiscal_year,
    fiscal_period, period_end)``, keeps the latest ``filed`` date and marks
    ``is_restated = True``.
    """
    resolved_cik = str(cik or company_facts_json.get("cik") or "").zfill(10)
    resolved_name = company_name or str(company_facts_json.get("entityName") or ticker)
    us_gaap = company_facts_json.get("facts", {}).get("us-gaap", {})
    metric_defs = metrics or CANONICAL_XBRL_TAGS

    # Track winning entry per (metric, fy, fp, period_end)
    chosen: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    seen_filings: dict[tuple[str, str, str, str], set[str]] = {}

    for metric_name, candidate_tags in metric_defs.items():
        for tag in candidate_tags:
            tag_payload = us_gaap.get(tag)
            if not tag_payload:
                continue
            units_map = tag_payload.get("units", {})
            if not units_map:
                continue
            # Prefer USD / USD/shares units; otherwise pick the first available unit.
            preferred_unit = None
            for candidate_unit in ("USD", "USD/shares", "shares"):
                if candidate_unit in units_map:
                    preferred_unit = candidate_unit
                    break
            if preferred_unit is None:
                preferred_unit = next(iter(units_map.keys()))

            for obs in units_map[preferred_unit]:
                form = str(obs.get("form", "")).upper()
                if form not in _ALLOWED_FORMS:
                    continue
                val = obs.get("val")
                fy = obs.get("fy")
                fp = str(obs.get("fp", "")).upper()
                period_end = str(obs.get("end", ""))
                filed_at = str(obs.get("filed", ""))
                accn = str(obs.get("accn", ""))
                if val is None or fy is None or not period_end or not fp:
                    continue

                # Only match fiscal-year / quarterly records (skip malformed placeholders).
                key = (metric_name, str(fy), fp, period_end)
                seen_filings.setdefault(key, set()).add(accn or filed_at)

                existing = chosen.get(key)
                if existing is not None:
                    # Prefer higher-priority tag if already set for a different tag?
                    # Only replace if newer filing date (restatement/amendment) for the same tag,
                    # or if existing came from a lower-priority tag.
                    if existing["tag"] != tag:
                        continue
                    if filed_at <= existing["filed_at"]:
                        continue

                chosen[key] = {
                    "cik": resolved_cik,
                    "ticker": ticker.upper(),
                    "company_name": resolved_name,
                    "metric_name": metric_name,
                    "taxonomy": "us-gaap",
                    "tag": tag,
                    "unit": preferred_unit,
                    "fiscal_year": str(fy),
                    "fiscal_period": fp,
                    "period_start": str(obs.get("start") or "") or None,
                    "period_end": period_end,
                    "filed_at": filed_at,
                    "form_type": form,
                    "accession_number": accn or None,
                    "value": float(val),
                    "is_restated": False,
                }

    rows: list[dict[str, Any]] = []
    for key, row in chosen.items():
        if len(seen_filings.get(key, set())) > 1 or row["form_type"].endswith("/A"):
            row["is_restated"] = True
        rows.append(row)

    rows.sort(key=lambda r: (r["metric_name"], r["period_end"], r["fiscal_period"]), reverse=True)
    return rows


def fetch_company_facts(ticker: str) -> list[dict[str, Any]]:
    """Fetch and normalize SEC EDGAR XBRL facts for ``ticker``."""
    resolved = resolve_cik(ticker)
    if resolved is None:
        logger.warning("Could not resolve SEC CIK for '%s'.", ticker)
        return []

    sym, cik, company_name = resolved
    url = _COMPANY_FACTS_URL.format(cik=cik)
    resp = safe_fetch(
        url,
        headers={"User-Agent": settings.sec_user_agent},
        timeout=20.0,
        max_bytes=40 * 1024 * 1024,
    )
    data = json.loads(resp.content.decode("utf-8"))
    return extract_canonical_facts(data, ticker=sym, cik=cik, company_name=company_name)

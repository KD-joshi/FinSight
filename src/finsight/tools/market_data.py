"""Live market data tool powered by yfinance for general finance research."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class MarketSnapshot(BaseModel):
    ticker: str
    company_name: str | None = None
    currency: str | None = None
    price: float | None = None
    previous_close: float | None = None
    day_change_pct: float | None = None
    market_cap: float | None = None
    trailing_pe: float | None = None
    forward_pe: float | None = None
    eps_ttm: float | None = None
    dividend_yield: float | None = None
    fifty_two_week_high: float | None = None
    fifty_two_week_low: float | None = None
    sector: str | None = None
    industry: str | None = None
    fetched_at: str


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
        return out if out == out else None  # reject NaN
    except (TypeError, ValueError):
        return None


def get_market_snapshot(ticker: str, *, ticker_factory: Any | None = None) -> MarketSnapshot | None:
    """Return a structured market snapshot for ``ticker`` (or ``None`` on failure)."""
    symbol = (ticker or "").strip().upper().lstrip("$")
    if not symbol:
        return None

    try:
        if ticker_factory is None:
            import yfinance as yf

            yf_ticker = yf.Ticker(symbol)
        else:
            yf_ticker = ticker_factory(symbol)

        info: dict[str, Any] = dict(getattr(yf_ticker, "info", {}) or {})
        if not info:
            return None

        price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        prev_close = _safe_float(info.get("previousClose") or info.get("regularMarketPreviousClose"))
        day_change_pct = None
        if price is not None and prev_close not in (None, 0):
            day_change_pct = round(((price - prev_close) / prev_close) * 100.0, 2)

        return MarketSnapshot(
            ticker=symbol,
            company_name=info.get("longName") or info.get("shortName"),
            currency=info.get("currency"),
            price=price,
            previous_close=prev_close,
            day_change_pct=day_change_pct,
            market_cap=_safe_float(info.get("marketCap")),
            trailing_pe=_safe_float(info.get("trailingPE")),
            forward_pe=_safe_float(info.get("forwardPE")),
            eps_ttm=_safe_float(info.get("trailingEps")),
            dividend_yield=_safe_float(info.get("dividendYield")),
            fifty_two_week_high=_safe_float(info.get("fiftyTwoWeekHigh")),
            fifty_two_week_low=_safe_float(info.get("fiftyTwoWeekLow")),
            sector=info.get("sector"),
            industry=info.get("industry"),
            fetched_at=datetime.now(UTC).isoformat(),
        )
    except Exception:
        logger.warning("Failed to fetch market snapshot for %s.", symbol, exc_info=True)
        return None


def get_price_history_summary(
    ticker: str,
    period: str = "1y",
    *,
    ticker_factory: Any | None = None,
) -> dict[str, Any] | None:
    """Summarize historical closing prices over ``period`` (e.g. ``1mo``, ``6mo``, ``1y``)."""
    symbol = (ticker or "").strip().upper().lstrip("$")
    if not symbol:
        return None

    try:
        if ticker_factory is None:
            import yfinance as yf

            yf_ticker = yf.Ticker(symbol)
        else:
            yf_ticker = ticker_factory(symbol)

        hist = yf_ticker.history(period=period)
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None

        closes = hist["Close"].dropna()
        if closes.empty:
            return None

        start_close = float(closes.iloc[0])
        end_close = float(closes.iloc[-1])
        period_return_pct = (
            round(((end_close - start_close) / start_close) * 100.0, 2)
            if start_close != 0
            else None
        )

        return {
            "ticker": symbol,
            "period": period,
            "data_points": int(len(closes)),
            "start_close": round(start_close, 4),
            "end_close": round(end_close, 4),
            "high": round(float(closes.max()), 4),
            "low": round(float(closes.min()), 4),
            "period_return_pct": period_return_pct,
        }
    except Exception:
        logger.warning("Failed to fetch price history for %s (%s).", symbol, period, exc_info=True)
        return None

"""
data.py — Provider-abstracted market-data layer
================================================
This module is the ONLY place that talks to the outside world. The MCP tools in
``server.py`` call these functions and never touch HTTP or yfinance directly.

Providers
---------
    • Finnhub (async, httpx) — quotes, company profile, fundamentals, news,
      market status. Requires ``FINNHUB_API_KEY``.
    • yfinance (sync)        — historical OHLCV. Used as a fallback because
      Finnhub's *free* tier does not serve stock candles. yfinance is blocking,
      so it is run in a worker thread via ``anyio.to_thread`` to avoid stalling
      the async event loop — a deliberate demonstration of correct async hygiene
      inside an MCP server.

Cross-cutting
-------------
    • A tiny in-memory TTL cache (``settings.cache_ttl_seconds``) throttles
      repeated calls so we stay under Finnhub's ~60 req/min free limit.
    • All logging goes to STDERR. Never print to STDOUT: on an stdio MCP server
      STDOUT carries the JSON-RPC protocol and any stray print corrupts it.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import anyio
import httpx

from .config import settings

log = logging.getLogger("learn_mcp.data")


# ── Errors ─────────────────────────────────────────────────────────────────
class DataError(RuntimeError):
    """Raised for any data-layer failure with a human-readable message."""


class FinnhubAccessError(DataError):
    """Finnhub returned 401/403 — missing key or endpoint not on your plan."""


# ── TTL cache ────────────────────────────────────────────────────────────────
_cache: dict[str, tuple[float, object]] = {}


def _cache_get(key: str):
    hit = _cache.get(key)
    if hit is None:
        return None
    expires_at, value = hit
    if time.monotonic() >= expires_at:
        _cache.pop(key, None)
        return None
    return value


def _cache_set(key: str, value: object) -> None:
    ttl = settings.cache_ttl_seconds
    if ttl <= 0:
        return
    _cache[key] = (time.monotonic() + ttl, value)


def clear_cache() -> None:
    """Drop all cached responses (handy in tests / manual refresh)."""
    _cache.clear()


# ── Finnhub REST (async) ─────────────────────────────────────────────────────
def _require_finnhub() -> None:
    if not settings.has_finnhub:
        raise FinnhubAccessError(
            "FINNHUB_API_KEY is not set. Add it to your .env "
            "(get a free key at https://finnhub.io/register)."
        )


async def _finnhub_get(path: str, params: dict) -> dict | list:
    """GET a Finnhub endpoint, returning parsed JSON. Raises DataError on failure."""
    _require_finnhub()
    url = f"{settings.finnhub_base_url}{path}"
    q = {**params, "token": settings.finnhub_api_key}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=q)
    except httpx.HTTPError as exc:
        raise DataError(f"network error calling Finnhub {path}: {exc}") from exc

    if resp.status_code in (401, 403):
        raise FinnhubAccessError(
            f"Finnhub denied {path} (HTTP {resp.status_code}). Your key may lack "
            "access to this endpoint on the free tier."
        )
    if resp.status_code == 429:
        raise DataError("Finnhub rate limit hit (429). Wait a minute and retry.")
    if resp.status_code != 200:
        raise DataError(f"Finnhub {path} returned HTTP {resp.status_code}.")
    return resp.json()


async def get_quote(symbol: str) -> dict:
    """Latest quote: price, change, day range, previous close."""
    symbol = symbol.upper().strip()
    key = f"quote:{symbol}"
    if (cached := _cache_get(key)) is not None:
        return cached  # type: ignore[return-value]

    data = await _finnhub_get("/quote", {"symbol": symbol})
    if not isinstance(data, dict) or data.get("c") in (None, 0):
        raise DataError(f"No quote for {symbol!r} (unknown ticker?).")

    out = {
        "symbol": symbol,
        "price": data.get("c"),
        "change": data.get("d"),
        "percent_change": data.get("dp"),
        "high": data.get("h"),
        "low": data.get("l"),
        "open": data.get("o"),
        "previous_close": data.get("pc"),
    }
    _cache_set(key, out)
    return out


async def get_profile(symbol: str) -> dict:
    """Company profile: name, exchange, industry, market cap, currency, url."""
    symbol = symbol.upper().strip()
    key = f"profile:{symbol}"
    if (cached := _cache_get(key)) is not None:
        return cached  # type: ignore[return-value]

    data = await _finnhub_get("/stock/profile2", {"symbol": symbol})
    if not isinstance(data, dict) or not data:
        raise DataError(f"No company profile for {symbol!r}.")

    out = {
        "symbol": symbol,
        "name": data.get("name"),
        "exchange": data.get("exchange"),
        "industry": data.get("finnhubIndustry"),
        "country": data.get("country"),
        "currency": data.get("currency"),
        "market_cap_millions": data.get("marketCapitalization"),
        "shares_outstanding_millions": data.get("shareOutstanding"),
        "ipo": data.get("ipo"),
        "website": data.get("weburl"),
        "logo": data.get("logo"),
    }
    _cache_set(key, out)
    return out


async def get_fundamentals(symbol: str) -> dict:
    """Key fundamental metrics (P/E, EPS, 52wk range, beta, margins)."""
    symbol = symbol.upper().strip()
    key = f"fundamentals:{symbol}"
    if (cached := _cache_get(key)) is not None:
        return cached  # type: ignore[return-value]

    data = await _finnhub_get("/stock/metric", {"symbol": symbol, "metric": "all"})
    metric = data.get("metric", {}) if isinstance(data, dict) else {}
    if not metric:
        raise DataError(f"No fundamental metrics for {symbol!r}.")

    out = {
        "symbol": symbol,
        "pe_ttm": metric.get("peTTM") or metric.get("peBasicExclExtraTTM"),
        "eps_ttm": metric.get("epsTTM") or metric.get("epsBasicExclExtraItemsTTM"),
        "pb": metric.get("pb"),
        "beta": metric.get("beta"),
        "52_week_high": metric.get("52WeekHigh"),
        "52_week_low": metric.get("52WeekLow"),
        "dividend_yield_pct": metric.get("currentDividendYieldTTM"),
        "gross_margin_pct": metric.get("grossMarginTTM"),
        "net_margin_pct": metric.get("netProfitMarginTTM"),
        "roe_pct": metric.get("roeTTM"),
    }
    _cache_set(key, out)
    return out


async def get_company_news(symbol: str, days: int = 7) -> list[dict]:
    """Recent company-news headlines from the last ``days`` days."""
    symbol = symbol.upper().strip()
    days = max(1, min(days, 30))
    key = f"news:{symbol}:{days}"
    if (cached := _cache_get(key)) is not None:
        return cached  # type: ignore[return-value]

    today = datetime.now(timezone.utc).date()
    frm = (today - timedelta(days=days)).isoformat()
    to = today.isoformat()
    data = await _finnhub_get("/company-news", {"symbol": symbol, "from": frm, "to": to})
    items = data if isinstance(data, list) else []

    out = [
        {
            "headline": it.get("headline"),
            "summary": it.get("summary"),
            "source": it.get("source"),
            "url": it.get("url"),
            "datetime": (
                datetime.fromtimestamp(it["datetime"], tz=timezone.utc).isoformat()
                if it.get("datetime")
                else None
            ),
        }
        for it in items[:15]
    ]
    _cache_set(key, out)
    return out


async def get_market_status(exchange: str = "US") -> dict:
    """Whether the given exchange is currently open."""
    key = f"market:{exchange}"
    if (cached := _cache_get(key)) is not None:
        return cached  # type: ignore[return-value]
    data = await _finnhub_get("/stock/market-status", {"exchange": exchange})
    out = data if isinstance(data, dict) else {"raw": data}
    _cache_set(key, out)
    return out


# ── Historical OHLCV (Finnhub → yfinance fallback) ───────────────────────────
async def _finnhub_candles(symbol: str, days: int) -> dict:
    """Finnhub daily candles. Raises FinnhubAccessError on free-tier tickers."""
    now = int(time.time())
    frm = now - days * 86_400
    data = await _finnhub_get(
        "/stock/candle", {"symbol": symbol, "resolution": "D", "from": frm, "to": now}
    )
    if not isinstance(data, dict) or data.get("s") != "ok":
        raise DataError(f"Finnhub returned no candle data for {symbol!r}.")
    ts = data.get("t", [])
    return {
        "symbol": symbol,
        "source": "finnhub",
        "dates": [datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat() for t in ts],
        "closes": [float(c) for c in data.get("c", [])],
    }


def _yfinance_candles_sync(symbol: str, days: int) -> dict:
    """Blocking yfinance fetch — always called via anyio.to_thread."""
    import yfinance as yf  # local import: heavy, and only needed on the fallback path

    end = datetime.now(timezone.utc)
    # Pad the window so weekends/holidays still leave enough trading rows.
    start = end - timedelta(days=int(days * 1.6) + 10)
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start.date(), end=(end.date() + timedelta(days=1)),
                            interval="1d", auto_adjust=True)
    except Exception as exc:  # yfinance/curl raise a variety of network errors
        raise DataError(f"yfinance fetch for {symbol!r} failed: {exc}") from exc
    if df is None or df.empty or "Close" not in df.columns:
        raise DataError(f"yfinance returned no history for {symbol!r} (unknown ticker?).")

    closes = [float(x) for x in df["Close"].dropna().tolist()]
    dates = [d.date().isoformat() for d in df.index.to_pydatetime()][: len(closes)]
    if not closes:
        raise DataError(f"yfinance history for {symbol!r} had no closes.")
    return {"symbol": symbol, "source": "yfinance", "dates": dates, "closes": closes}


async def get_historical(symbol: str, days: int = 180) -> dict:
    """
    Return daily closing prices for ``symbol`` over the last ``days`` days.

    Source selection follows ``HISTORICAL_PROVIDER``:
        auto     → try Finnhub candles, fall back to yfinance on access/no-data
        finnhub  → Finnhub only
        yfinance → yfinance only

    Result: ``{symbol, source, dates: [...], closes: [...]}`` (oldest → newest).
    """
    symbol = symbol.upper().strip()
    days = max(5, min(days, 3650))
    key = f"hist:{symbol}:{days}:{settings.historical_provider}"
    if (cached := _cache_get(key)) is not None:
        return cached  # type: ignore[return-value]

    provider = settings.historical_provider
    result: dict | None = None

    if provider in ("finnhub", "auto") and settings.has_finnhub:
        try:
            result = await _finnhub_candles(symbol, days)
        except DataError as exc:  # FinnhubAccessError is a subclass — one catch suffices
            if provider == "finnhub":
                raise
            log.info("Finnhub candles unavailable for %s (%s); using yfinance.", symbol, exc)

    if result is None:
        if provider == "finnhub":
            raise DataError("HISTORICAL_PROVIDER=finnhub but no Finnhub key/candle access.")
        # yfinance path (explicit, or the auto fallback)
        result = await anyio.to_thread.run_sync(_yfinance_candles_sync, symbol, days)

    _cache_set(key, result)
    return result

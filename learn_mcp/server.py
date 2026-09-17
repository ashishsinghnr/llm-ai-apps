"""
server.py — The MCP server: Tools + Resources + Prompts
=======================================================
This is the wiring layer. It stays thin: every decorated function delegates to
``data`` / ``indicators`` / ``prediction`` / ``storage`` and shapes the result.

The file is organised to make the three MCP primitives obvious:

    ┌─ TOOLS ─────────────────────────────────────────────────────────────┐
    │ Model-invoked actions. Side effects + computation. e.g. get_quote,   │
    │ compute_indicators, predict_price, analyze_stock, manage_watchlist.  │
    └──────────────────────────────────────────────────────────────────────┘
    ┌─ RESOURCES ─────────────────────────────────────────────────────────┐
    │ Read-only, URI-addressed data the client can load into context.      │
    │ e.g. watchlist://current, stock://{symbol}/snapshot, config://...    │
    └──────────────────────────────────────────────────────────────────────┘
    ┌─ PROMPTS ───────────────────────────────────────────────────────────┐
    │ Reusable workflow templates the user can pick in the client. They    │
    │ orchestrate the tools/resources above into a repeatable analysis.    │
    └──────────────────────────────────────────────────────────────────────┘

Transport: stdio (the default). Launch with:  python -m learn_mcp.server
"""

from __future__ import annotations

import logging
import sys

from mcp.server.fastmcp import FastMCP

from . import data, indicators, prediction, storage
from .config import DISCLAIMER, settings

# CRITICAL: log to STDERR only. On stdio transport, STDOUT is the JSON-RPC
# channel — a stray print/log there corrupts the protocol.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
# httpx logs the full request URL at INFO — which includes the Finnhub token in
# the query string. Quiet it so the API key never lands in logs.
logging.getLogger("httpx").setLevel(logging.WARNING)

log = logging.getLogger("learn_mcp.server")

mcp = FastMCP(
    "stock-analysis",
    instructions=(
        "Financial stock analysis & prediction server. Use the tools to fetch "
        "quotes, fundamentals, technical indicators, news, and statistical price "
        "forecasts. Resources expose the watchlist and per-ticker snapshots. "
        "Prompts provide ready-made analysis workflows. All predictions are "
        "statistical and educational — never financial advice."
    ),
)


def _err(message: str) -> dict:
    """Uniform structured error payload so the model can read and react to it."""
    return {"error": message}


# ═══════════════════════════════════════════════════════════════════════════
# TOOLS
# ═══════════════════════════════════════════════════════════════════════════

@mcp.tool()
async def get_quote(symbol: str) -> dict:
    """Get the latest quote for a stock: price, change, day range, previous close.

    Args:
        symbol: Ticker, e.g. "AAPL", "MSFT", "TSLA".
    """
    try:
        return await data.get_quote(symbol)
    except data.DataError as exc:
        return _err(str(exc))


@mcp.tool()
async def get_company_profile(symbol: str) -> dict:
    """Get company profile: name, exchange, industry, market cap, currency, website.

    Args:
        symbol: Ticker symbol.
    """
    try:
        return await data.get_profile(symbol)
    except data.DataError as exc:
        return _err(str(exc))


@mcp.tool()
async def get_fundamentals(symbol: str) -> dict:
    """Get key fundamentals: P/E, EPS, P/B, beta, 52-week range, margins, ROE.

    Args:
        symbol: Ticker symbol.
    """
    try:
        return await data.get_fundamentals(symbol)
    except data.DataError as exc:
        return _err(str(exc))


@mcp.tool()
async def get_historical(symbol: str, days: int = 180) -> dict:
    """Get daily closing prices over a lookback window (oldest → newest).

    Returns a compact summary plus the raw close series and which data source
    was used (Finnhub or the yfinance fallback).

    Args:
        symbol: Ticker symbol.
        days: Calendar-day lookback (5–3650). Default 180.
    """
    try:
        hist = await data.get_historical(symbol, days)
        closes = hist["closes"]
        return {
            "symbol": hist["symbol"],
            "source": hist["source"],
            "points": len(closes),
            "start": hist["dates"][0] if hist["dates"] else None,
            "end": hist["dates"][-1] if hist["dates"] else None,
            "first_close": closes[0] if closes else None,
            "last_close": closes[-1] if closes else None,
            "closes": [round(c, 4) for c in closes],
            "dates": hist["dates"],
        }
    except data.DataError as exc:
        return _err(str(exc))


@mcp.tool()
async def compute_indicators(symbol: str, days: int = 180) -> dict:
    """Compute technical indicators (SMA, EMA, RSI, MACD, Bollinger) with readings.

    Fetches history, then computes each indicator plus a plain-language
    interpretation and a coarse rule-based BUY/HOLD/SELL signal.

    Args:
        symbol: Ticker symbol.
        days: Calendar-day lookback for the price history. Default 180.
    """
    try:
        hist = await data.get_historical(symbol, days)
        ind = indicators.compute_all(hist["closes"])
        sig = indicators.signal_score(ind)
        return {
            "symbol": hist["symbol"],
            "source": hist["source"],
            "indicators": ind,
            "technical_signal": sig,
            "disclaimer": DISCLAIMER,
        }
    except (data.DataError, ValueError) as exc:
        return _err(str(exc))


@mcp.tool()
async def predict_price(
    symbol: str,
    horizon_days: int = 5,
    method: str = "gbm",
    seed: int | None = None,
) -> dict:
    """Forecast a stock's price using a transparent statistical model.

    Methods:
        "gbm"    — Monte Carlo Geometric Brownian Motion (expected price + 5/95
                   percentile band + probability of finishing higher).
        "linear" — log-price trend extrapolation with a residual band.

    Args:
        symbol: Ticker symbol.
        horizon_days: Trading days ahead to project (1–252, i.e. up to ~1 year).
            Default 5. Note: bands widen with the square root of the horizon, so
            long forecasts (e.g. ~126d ≈ 6 months) carry very wide uncertainty.
        method: "gbm" or "linear". Default "gbm".
        seed: Optional RNG seed for reproducible Monte Carlo runs.
    """
    if horizon_days < 1 or horizon_days > 252:
        return _err("horizon_days must be between 1 and 252 (~1 trading year).")
    try:
        hist = await data.get_historical(symbol, days=max(120, horizon_days * 4))
        result = prediction.forecast(hist["closes"], horizon_days, method, seed=seed)
        result["symbol"] = hist["symbol"]
        result["source"] = hist["source"]
        result["disclaimer"] = DISCLAIMER
        return result
    except (data.DataError, ValueError) as exc:
        return _err(str(exc))


@mcp.tool()
async def analyze_stock(symbol: str) -> dict:
    """Composite analysis: blends technicals + fundamentals into a rated view.

    Pulls the quote, fundamentals, and technical indicators, then reports a
    rule-based BUY/HOLD/SELL signal with the individual cues that produced it.
    Fundamentals are best-effort (require a Finnhub key); technicals work via
    the yfinance fallback regardless.

    Args:
        symbol: Ticker symbol.
    """
    symbol = symbol.upper().strip()
    out: dict = {"symbol": symbol, "disclaimer": DISCLAIMER}

    # Technicals (always available via historical data).
    try:
        hist = await data.get_historical(symbol, days=180)
        ind = indicators.compute_all(hist["closes"])
        out["technical"] = {
            "source": hist["source"],
            "indicators": ind,
            "signal": indicators.signal_score(ind),
        }
    except (data.DataError, ValueError) as exc:
        out["technical"] = _err(str(exc))

    # Quote (best-effort; needs Finnhub).
    try:
        out["quote"] = await data.get_quote(symbol)
    except data.DataError as exc:
        out["quote"] = _err(str(exc))

    # Fundamentals (best-effort; needs Finnhub).
    try:
        out["fundamentals"] = await data.get_fundamentals(symbol)
    except data.DataError as exc:
        out["fundamentals"] = _err(str(exc))

    return out


@mcp.tool()
async def compare_stocks(symbols: list[str]) -> dict:
    """Compare several tickers side-by-side on price, technicals, and fundamentals.

    Args:
        symbols: List of tickers, e.g. ["AAPL", "MSFT", "GOOGL"] (max 8).
    """
    symbols = [s.upper().strip() for s in symbols if s.strip()][:8]
    if not symbols:
        return _err("Provide at least one ticker.")

    rows = []
    for sym in symbols:
        row: dict = {"symbol": sym}
        try:
            hist = await data.get_historical(sym, days=180)
            ind = indicators.compute_all(hist["closes"])
            row["last_close"] = ind["latest_close"]
            row["rsi14"] = ind["rsi14"]
            row["signal"] = indicators.signal_score(ind)["signal"]
        except (data.DataError, ValueError) as exc:
            row["technical_error"] = str(exc)
        try:
            f = await data.get_fundamentals(sym)
            row["pe_ttm"] = f["pe_ttm"]
            row["beta"] = f["beta"]
        except data.DataError:
            pass  # fundamentals optional
        rows.append(row)

    return {"comparison": rows, "disclaimer": DISCLAIMER}


@mcp.tool()
async def get_company_news(symbol: str, days: int = 7) -> dict:
    """Get recent company-news headlines (last 1–30 days) from Finnhub.

    Args:
        symbol: Ticker symbol.
        days: Look-back window in days (1–30). Default 7.
    """
    try:
        items = await data.get_company_news(symbol, days)
        return {"symbol": symbol.upper().strip(), "count": len(items), "news": items}
    except data.DataError as exc:
        return _err(str(exc))


@mcp.tool()
def manage_watchlist(action: str, symbol: str = "") -> dict:
    """Manage the persisted watchlist backing the watchlist://current resource.

    Args:
        action: One of "add", "remove", "list", "clear".
        symbol: Ticker (required for add/remove).
    """
    action = action.lower().strip()
    try:
        if action == "list":
            wl = storage.get_watchlist()
        elif action == "add":
            wl = storage.add(symbol)
        elif action == "remove":
            wl = storage.remove(symbol)
        elif action == "clear":
            wl = storage.clear()
        else:
            return _err(f"Unknown action {action!r}; use add/remove/list/clear.")
    except ValueError as exc:
        return _err(str(exc))
    return {"action": action, "watchlist": wl, "count": len(wl)}


# ═══════════════════════════════════════════════════════════════════════════
# RESOURCES  (read-only, URI-addressed)
# ═══════════════════════════════════════════════════════════════════════════

@mcp.resource("watchlist://current", mime_type="application/json")
def watchlist_resource() -> dict:
    """The user's current watchlist (kept in sync with manage_watchlist)."""
    wl = storage.get_watchlist()
    return {"watchlist": wl, "count": len(wl)}


@mcp.resource("stock://{symbol}/snapshot", mime_type="application/json")
async def snapshot_resource(symbol: str) -> dict:
    """A quick snapshot for a ticker: latest quote + headline fundamentals."""
    out: dict = {"symbol": symbol.upper().strip()}
    try:
        out["quote"] = await data.get_quote(symbol)
    except data.DataError as exc:
        out["quote"] = _err(str(exc))
    try:
        f = await data.get_fundamentals(symbol)
        out["fundamentals"] = {
            "pe_ttm": f["pe_ttm"],
            "eps_ttm": f["eps_ttm"],
            "52_week_high": f["52_week_high"],
            "52_week_low": f["52_week_low"],
            "beta": f["beta"],
        }
    except data.DataError as exc:
        out["fundamentals"] = _err(str(exc))
    return out


@mcp.resource("stock://{symbol}/profile", mime_type="application/json")
async def profile_resource(symbol: str) -> dict:
    """Company profile for a ticker."""
    try:
        return await data.get_profile(symbol)
    except data.DataError as exc:
        return _err(str(exc))


@mcp.resource("market://status", mime_type="application/json")
async def market_status_resource() -> dict:
    """Whether the US market is currently open (Finnhub)."""
    try:
        return await data.get_market_status("US")
    except data.DataError as exc:
        return _err(str(exc))


@mcp.resource("config://providers", mime_type="application/json")
def providers_resource() -> dict:
    """Meta-resource: which data providers are active and how caching is set."""
    return {
        "finnhub_configured": settings.has_finnhub,
        "historical_provider": settings.historical_provider,
        "cache_ttl_seconds": settings.cache_ttl_seconds,
        "notes": (
            "Finnhub free tier lacks stock candles; historical data falls back "
            "to yfinance so indicators/prediction still work."
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════
# PROMPTS  (reusable analysis workflows)
# ═══════════════════════════════════════════════════════════════════════════

@mcp.prompt(title="Analyze a ticker")
def analyze_ticker(symbol: str) -> str:
    """Full guided analysis workflow for one stock."""
    return (
        f"You are an equity analyst. Produce a structured analysis of {symbol.upper()}.\n\n"
        "Follow these steps, using the server's tools/resources:\n"
        f"1. Read the resource `stock://{symbol.upper()}/snapshot` for price + key metrics.\n"
        f"2. Call `compute_indicators(\"{symbol.upper()}\")` and summarise the trend "
        "(RSI, MACD, moving averages, Bollinger).\n"
        f"3. Call `predict_price(\"{symbol.upper()}\", horizon_days=5, method=\"gbm\")` "
        "and report the expected price, the 5–95% band, and probability of finishing up.\n"
        f"4. Call `get_company_news(\"{symbol.upper()}\", days=7)` and note any catalysts.\n"
        "5. Conclude with a clear BUY / HOLD / SELL view, the top 3 reasons, and the key "
        "risks.\n\n"
        "End with the educational disclaimer. Do not present this as financial advice."
    )


@mcp.prompt(title="Compare tickers")
def compare_tickers(symbols: str) -> str:
    """Compare a comma-separated list of tickers (e.g. \"AAPL, MSFT, GOOGL\")."""
    tickers = ", ".join(s.strip().upper() for s in symbols.split(",") if s.strip())
    return (
        f"Compare these stocks head-to-head: {tickers}.\n\n"
        f"1. Call `compare_stocks([{tickers}])` for the side-by-side metric table.\n"
        "2. For any ticker that looks interesting, drill in with `compute_indicators` "
        "and `get_fundamentals`.\n"
        "3. Rank them from most to least attractive right now, and justify the ranking "
        "on both technicals and valuation.\n\n"
        "End with the educational disclaimer."
    )


@mcp.prompt(title="Portfolio review")
def portfolio_review() -> str:
    """Review every stock currently on the watchlist."""
    return (
        "Review my watchlist.\n\n"
        "1. Read the resource `watchlist://current` to get my tickers.\n"
        "2. For each ticker, call `analyze_stock` and summarise its signal in one line.\n"
        "3. Flag any names that are technically overbought/oversold or that have "
        "notable recent news.\n"
        "4. Give an overall read on the watchlist's posture (risk-on / risk-off) and "
        "suggest which names deserve a closer look.\n\n"
        "End with the educational disclaimer."
    )


@mcp.prompt(title="Explain a prediction")
def explain_prediction(symbol: str, horizon_days: int = 5) -> str:
    """Run and narrate a price forecast, in plain language, with caveats."""
    return (
        f"Explain a {horizon_days}-day price forecast for {symbol.upper()} to a "
        "non-technical investor.\n\n"
        f"1. Call `predict_price(\"{symbol.upper()}\", horizon_days={horizon_days}, "
        "method=\"gbm\")` and also `method=\"linear\"`.\n"
        "2. Explain in plain English what each model assumes and why they might differ.\n"
        "3. Translate the expected price, the 5–95% range, and probability-up into "
        "intuitive terms.\n"
        "4. Be explicit about what the models DON'T know (news, earnings, macro shocks) "
        "and why the range matters more than the point estimate.\n\n"
        "End with the educational disclaimer."
    )


def main() -> None:
    """Console entry point — run the server over stdio."""
    log.info(
        "Starting stock-analysis MCP server (finnhub=%s, historical=%s)",
        settings.has_finnhub,
        settings.historical_provider,
    )
    mcp.run()


if __name__ == "__main__":
    main()

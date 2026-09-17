"""
indicators.py — Technical indicators (pure functions, no network)
=================================================================
Every function takes a sequence of **closing prices** (oldest → newest) and
returns plain Python numbers. Keeping this module free of I/O makes the math
unit-testable against known values (see ``tests/test_indicators.py``) and keeps
the MCP tools in ``server.py`` thin.

Indicators implemented:
    • SMA  — Simple Moving Average
    • EMA  — Exponential Moving Average
    • RSI  — Relative Strength Index (Wilder's smoothing)
    • MACD — Moving Average Convergence Divergence (+ signal + histogram)
    • Bollinger Bands — SMA ± k·σ

``compute_all`` bundles the latest values together with a short plain-language
interpretation of each, which the ``compute_indicators`` tool surfaces to the LLM.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _series(prices: Sequence[float]) -> pd.Series:
    """Coerce input to a float Series, dropping NaNs. Raises on empty input."""
    s = pd.Series(list(prices), dtype="float64").dropna()
    if s.empty:
        raise ValueError("price series is empty")
    return s.reset_index(drop=True)


def sma(prices: Sequence[float], window: int = 20) -> float:
    """Latest Simple Moving Average over ``window`` closes."""
    s = _series(prices)
    if len(s) < window:
        raise ValueError(f"need ≥{window} points for SMA{window}, got {len(s)}")
    return float(s.rolling(window).mean().iloc[-1])


def ema(prices: Sequence[float], window: int = 20) -> float:
    """Latest Exponential Moving Average (span=window, standard convention)."""
    s = _series(prices)
    if len(s) < window:
        raise ValueError(f"need ≥{window} points for EMA{window}, got {len(s)}")
    return float(s.ewm(span=window, adjust=False).mean().iloc[-1])


def rsi(prices: Sequence[float], window: int = 14) -> float:
    """
    Latest RSI using Wilder's smoothing (the classic 14-period definition).

    RSI = 100 − 100 / (1 + RS),  RS = avg_gain / avg_loss.
    Returns a value in [0, 100]; 100.0 when there are no losses in the window.
    """
    s = _series(prices)
    if len(s) < window + 1:
        raise ValueError(f"need ≥{window + 1} points for RSI{window}, got {len(s)}")

    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    # Wilder's smoothing == EMA with alpha = 1/window.
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean().iloc[-1]
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean().iloc[-1]

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100.0 - 100.0 / (1.0 + rs))


def macd(
    prices: Sequence[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict[str, float]:
    """
    MACD line, signal line, and histogram (latest values).

    macd = EMA(fast) − EMA(slow); signal = EMA(macd, signal); hist = macd − signal.
    """
    s = _series(prices)
    if len(s) < slow:
        raise ValueError(f"need ≥{slow} points for MACD, got {len(s)}")

    ema_fast = s.ewm(span=fast, adjust=False).mean()
    ema_slow = s.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    m = float(macd_line.iloc[-1])
    sig = float(signal_line.iloc[-1])
    return {"macd": m, "signal": sig, "histogram": m - sig}


def bollinger(
    prices: Sequence[float],
    window: int = 20,
    num_std: float = 2.0,
) -> dict[str, float]:
    """Bollinger Bands: middle = SMA(window), upper/lower = middle ± k·σ."""
    s = _series(prices)
    if len(s) < window:
        raise ValueError(f"need ≥{window} points for Bollinger{window}, got {len(s)}")

    mid = s.rolling(window).mean().iloc[-1]
    std = s.rolling(window).std(ddof=0).iloc[-1]  # population std, matches most charts
    return {
        "upper": float(mid + num_std * std),
        "middle": float(mid),
        "lower": float(mid - num_std * std),
    }


# ── Interpretation helpers ────────────────────────────────────────────────
# Turn raw numbers into the plain-language cues an analyst would read off a chart.

def _interpret_rsi(value: float) -> str:
    if value >= 70:
        return "overbought (>70) — momentum stretched, pullback risk"
    if value <= 30:
        return "oversold (<30) — momentum washed out, bounce possible"
    return "neutral (30–70)"


def _interpret_macd(hist: float) -> str:
    if hist > 0:
        return "bullish — MACD above signal line"
    if hist < 0:
        return "bearish — MACD below signal line"
    return "flat — MACD crossing signal line"


def _interpret_price_vs_sma(price: float, sma_val: float) -> str:
    if price > sma_val:
        return "price above the average — uptrend bias"
    if price < sma_val:
        return "price below the average — downtrend bias"
    return "price at the average"


def _interpret_bollinger(price: float, band: dict[str, float]) -> str:
    if price >= band["upper"]:
        return "at/above upper band — statistically extended"
    if price <= band["lower"]:
        return "at/below lower band — statistically depressed"
    return "inside the bands — normal range"


def compute_all(prices: Sequence[float]) -> dict:
    """
    Compute every indicator whose lookback the data can support, plus a short
    interpretation for each. Indicators lacking enough data are reported as
    ``None`` with a "not enough data" note rather than raising, so the tool can
    still return partial results for short histories.
    """
    s = _series(prices)
    latest = float(s.iloc[-1])
    n = len(s)

    def _safe(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs), None
        except ValueError as exc:
            return None, str(exc)

    sma20, sma20_err = _safe(sma, s, 20)
    sma50, sma50_err = _safe(sma, s, 50)
    ema12, _ = _safe(ema, s, 12)
    ema26, _ = _safe(ema, s, 26)
    rsi14, rsi_err = _safe(rsi, s, 14)
    macd_v, macd_err = _safe(macd, s)
    boll, boll_err = _safe(bollinger, s, 20)

    out: dict = {
        "latest_close": round(latest, 4),
        "points": n,
        "sma20": None if sma20 is None else round(sma20, 4),
        "sma50": None if sma50 is None else round(sma50, 4),
        "ema12": None if ema12 is None else round(ema12, 4),
        "ema26": None if ema26 is None else round(ema26, 4),
        "rsi14": None if rsi14 is None else round(rsi14, 2),
        "macd": None if macd_v is None else {k: round(v, 4) for k, v in macd_v.items()},
        "bollinger": None if boll is None else {k: round(v, 4) for k, v in boll.items()},
        "interpretation": {},
    }

    interp = out["interpretation"]
    interp["rsi14"] = _interpret_rsi(rsi14) if rsi14 is not None else rsi_err
    interp["macd"] = _interpret_macd(macd_v["histogram"]) if macd_v else macd_err
    interp["sma20"] = (
        _interpret_price_vs_sma(latest, sma20) if sma20 is not None else sma20_err
    )
    interp["sma50"] = (
        _interpret_price_vs_sma(latest, sma50) if sma50 is not None else sma50_err
    )
    interp["bollinger"] = (
        _interpret_bollinger(latest, boll) if boll else boll_err
    )
    return out


def signal_score(indicators: dict) -> dict:
    """
    Collapse the indicator bundle into a coarse BUY / HOLD / SELL signal.

    A transparent, rule-based tally (not a trained model): each cue votes +1
    (bullish) / −1 (bearish) / 0 (neutral). The net score maps to a label. This
    is intentionally simple and explainable — the votes are returned too.
    """
    votes: list[tuple[str, int, str]] = []
    price = indicators.get("latest_close")

    rsi14 = indicators.get("rsi14")
    if rsi14 is not None:
        if rsi14 <= 30:
            votes.append(("RSI oversold", +1, f"RSI={rsi14}"))
        elif rsi14 >= 70:
            votes.append(("RSI overbought", -1, f"RSI={rsi14}"))
        else:
            votes.append(("RSI neutral", 0, f"RSI={rsi14}"))

    macd_v = indicators.get("macd")
    if macd_v is not None:
        h = macd_v["histogram"]
        votes.append(("MACD", +1 if h > 0 else -1 if h < 0 else 0, f"hist={h}"))

    sma20 = indicators.get("sma20")
    if sma20 is not None and price is not None:
        votes.append(
            ("Price vs SMA20", +1 if price > sma20 else -1 if price < sma20 else 0,
             f"close={price} sma20={sma20}")
        )

    sma50 = indicators.get("sma50")
    if sma50 is not None and price is not None:
        votes.append(
            ("Price vs SMA50", +1 if price > sma50 else -1 if price < sma50 else 0,
             f"close={price} sma50={sma50}")
        )

    score = sum(v for _, v, _ in votes)
    if score >= 2:
        label = "BUY"
    elif score <= -2:
        label = "SELL"
    else:
        label = "HOLD"

    return {
        "signal": label,
        "score": score,
        "votes": [{"cue": c, "vote": v, "detail": d} for c, v, d in votes],
    }

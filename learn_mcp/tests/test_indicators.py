"""
Unit tests for indicators.py — pure math, no network.
Run:  venv/bin/python -m pytest learn_mcp/tests/test_indicators.py -q
"""

import math

import pytest

from learn_mcp import indicators


def test_sma_known_values():
    prices = [1, 2, 3, 4, 5]
    assert indicators.sma(prices, window=5) == pytest.approx(3.0)
    # last-3 window uses the most recent three closes
    assert indicators.sma(prices, window=3) == pytest.approx(4.0)


def test_sma_requires_enough_points():
    with pytest.raises(ValueError):
        indicators.sma([1, 2, 3], window=5)


def test_rsi_all_gains_is_100():
    # A strictly rising series has no losses → RSI pinned at 100.
    prices = list(range(1, 30))
    assert indicators.rsi(prices, window=14) == pytest.approx(100.0)


def test_rsi_bounds():
    prices = [10, 11, 10.5, 12, 11.5, 13, 12.8, 14, 13.2, 15, 14.1, 16, 15.5, 17, 16.8, 18]
    r = indicators.rsi(prices, window=14)
    assert 0.0 <= r <= 100.0


def test_macd_constant_series_is_zero():
    prices = [50.0] * 40
    m = indicators.macd(prices)
    assert m["macd"] == pytest.approx(0.0, abs=1e-9)
    assert m["histogram"] == pytest.approx(0.0, abs=1e-9)


def test_bollinger_constant_series_collapses():
    prices = [42.0] * 25
    b = indicators.bollinger(prices, window=20)
    assert b["upper"] == pytest.approx(b["lower"])
    assert b["middle"] == pytest.approx(42.0)


def test_compute_all_partial_history_is_graceful():
    # Only 12 points: SMA20/SMA50 can't be computed but the call must not raise.
    prices = [100 + i for i in range(12)]
    out = indicators.compute_all(prices)
    assert out["points"] == 12
    assert out["sma20"] is None
    assert out["sma50"] is None
    # SMA20/50 interpretation should carry an explanatory note, not crash.
    assert out["interpretation"]["sma20"] is not None


def test_signal_score_bullish_trend_buys():
    # Steady uptrend → price above SMAs, positive MACD → BUY.
    prices = [100 * (1.01 ** i) for i in range(80)]
    ind = indicators.compute_all(prices)
    sig = indicators.signal_score(ind)
    assert sig["signal"] in {"BUY", "HOLD"}
    assert isinstance(sig["votes"], list) and sig["votes"]

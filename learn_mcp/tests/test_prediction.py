"""
Unit tests for prediction.py — deterministic where possible (seeded RNG).
Run:  venv/bin/python -m pytest learn_mcp/tests/test_prediction.py -q
"""

import pytest

from learn_mcp import prediction


def _uptrend(n=120, start=100.0, daily=0.01):
    return [start * (1.0 + daily) ** i for i in range(n)]


def test_linear_projects_uptrend_higher():
    prices = _uptrend()
    r = prediction.predict_linear(prices, horizon_days=5)
    assert r["method"] == "linear"
    assert r["expected_price"] > r["current_price"]
    assert r["low_price"] <= r["expected_price"] <= r["high_price"]
    assert r["assumptions"]["fitted_daily_growth_pct"] == pytest.approx(1.0, abs=0.2)


def test_gbm_is_reproducible_with_seed():
    prices = _uptrend()
    a = prediction.predict_gbm(prices, horizon_days=5, n_paths=5000, seed=7)
    b = prediction.predict_gbm(prices, horizon_days=5, n_paths=5000, seed=7)
    assert a["expected_price"] == b["expected_price"]
    assert a["probability_up_pct"] == b["probability_up_pct"]


def test_gbm_band_and_probability_are_sane():
    prices = _uptrend()
    r = prediction.predict_gbm(prices, horizon_days=10, n_paths=5000, seed=1)
    assert r["low_price"] <= r["expected_price"] <= r["high_price"]
    assert 0.0 <= r["probability_up_pct"] <= 100.0
    # An uptrend with positive drift should lean bullish.
    assert r["probability_up_pct"] > 50.0


def test_forecast_dispatch_and_errors():
    prices = _uptrend()
    assert prediction.forecast(prices, method="gbm", seed=1)["method"] == "gbm"
    assert prediction.forecast(prices, method="linear")["method"] == "linear"
    with pytest.raises(ValueError):
        prediction.forecast(prices, method="arima")


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        prediction.predict_gbm([100.0], horizon_days=5)  # too few points
    with pytest.raises(ValueError):
        prediction.predict_linear([-1.0, 2.0, 3.0], horizon_days=5)  # non-positive price

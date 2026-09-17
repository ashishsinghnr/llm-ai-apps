"""
prediction.py — Transparent statistical price forecasters (no ML, no network)
==============================================================================
Two explainable models, both driven only by a history of closing prices:

    1. linear  — fit a least-squares trend line to log-prices and extrapolate.
                 Simple, deterministic; the confidence band comes from the
                 regression residual spread.

    2. gbm     — Geometric Brownian Motion Monte Carlo. Estimate daily drift μ
                 and volatility σ from log-returns, then simulate many random
                 price paths forward. The band is the empirical 5th/95th
                 percentile of the simulated terminal prices.

Neither model "knows" anything about news, earnings, or fundamentals — they
extrapolate past price behaviour only. That limitation is the whole teaching
point, and it is stated in every result via ``assumptions``.

All functions are pure and accept a ``seed`` for reproducible Monte Carlo runs
(so the unit tests can assert exact bounds).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

TRADING_DAYS_PER_YEAR = 252


def _closes(prices: Sequence[float]) -> np.ndarray:
    arr = np.asarray([p for p in prices if p is not None], dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        raise ValueError("need ≥2 finite prices to forecast")
    if np.any(arr <= 0):
        raise ValueError("prices must be positive (log-return models)")
    return arr


def _log_returns(closes: np.ndarray) -> np.ndarray:
    return np.diff(np.log(closes))


def predict_linear(prices: Sequence[float], horizon_days: int = 5) -> dict:
    """
    Least-squares trend on log-prices, extrapolated ``horizon_days`` ahead.

    The band is ±1.96·σ_resid around the projected log-price (≈95% under a
    normal-residuals assumption), converted back to price space.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be ≥1")

    closes = _closes(prices)
    n = closes.size
    t = np.arange(n, dtype="float64")
    log_p = np.log(closes)

    # slope (per-day log growth) and intercept
    slope, intercept = np.polyfit(t, log_p, 1)
    resid = log_p - (slope * t + intercept)
    sigma_resid = float(np.std(resid, ddof=2)) if n > 2 else 0.0

    t_future = n - 1 + horizon_days
    proj_log = slope * t_future + intercept
    expected = float(np.exp(proj_log))

    band = 1.96 * sigma_resid
    current = float(closes[-1])
    daily_growth = float(np.exp(slope) - 1.0)

    return {
        "method": "linear",
        "current_price": round(current, 4),
        "horizon_days": horizon_days,
        "expected_price": round(expected, 4),
        "low_price": round(float(np.exp(proj_log - band)), 4),
        "high_price": round(float(np.exp(proj_log + band)), 4),
        "expected_return_pct": round((expected / current - 1.0) * 100.0, 2),
        "assumptions": {
            "model": "log-price linear regression, ±1.96σ residual band",
            "fitted_daily_growth_pct": round(daily_growth * 100.0, 4),
            "history_points": n,
            "caveat": "Trend extrapolation; ignores news, earnings, regime change.",
        },
    }


def predict_gbm(
    prices: Sequence[float],
    horizon_days: int = 5,
    n_paths: int = 10_000,
    seed: int | None = None,
) -> dict:
    """
    Geometric Brownian Motion Monte Carlo forecast.

    μ, σ are estimated from historical daily log-returns. We simulate
    ``n_paths`` price paths ``horizon_days`` forward and summarise the terminal
    distribution: mean (expected), 5th/95th percentile (band), and the fraction
    of paths ending above today's price (probability-up).
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be ≥1")
    if n_paths < 100:
        raise ValueError("n_paths must be ≥100 for a stable estimate")

    closes = _closes(prices)
    rets = _log_returns(closes)
    mu = float(np.mean(rets))            # daily drift (log)
    sigma = float(np.std(rets, ddof=1))  # daily volatility (log)
    current = float(closes[-1])

    rng = np.random.default_rng(seed)
    # Simulate cumulative log-returns over the horizon for every path at once.
    shocks = rng.normal(
        loc=mu - 0.5 * sigma**2,  # Itô drift correction so E[S_T] = S_0·e^{μT}
        scale=sigma,
        size=(n_paths, horizon_days),
    )
    terminal = current * np.exp(shocks.sum(axis=1))

    expected = float(np.mean(terminal))
    low = float(np.percentile(terminal, 5))
    high = float(np.percentile(terminal, 95))
    prob_up = float(np.mean(terminal > current))

    ann_vol = sigma * np.sqrt(TRADING_DAYS_PER_YEAR)

    return {
        "method": "gbm",
        "current_price": round(current, 4),
        "horizon_days": horizon_days,
        "expected_price": round(expected, 4),
        "low_price": round(low, 4),           # 5th percentile
        "high_price": round(high, 4),         # 95th percentile
        "expected_return_pct": round((expected / current - 1.0) * 100.0, 2),
        "probability_up_pct": round(prob_up * 100.0, 1),
        "assumptions": {
            "model": "Geometric Brownian Motion Monte Carlo",
            "paths": n_paths,
            "daily_drift_pct": round(mu * 100.0, 4),
            "daily_volatility_pct": round(sigma * 100.0, 4),
            "annualized_volatility_pct": round(ann_vol * 100.0, 2),
            "history_points": int(closes.size),
            "caveat": "Assumes constant μ/σ and log-normal returns; no news/fundamentals.",
        },
    }


def forecast(
    prices: Sequence[float],
    horizon_days: int = 5,
    method: str = "gbm",
    seed: int | None = None,
) -> dict:
    """Dispatch to the requested forecaster. ``method`` ∈ {"gbm", "linear"}."""
    method = method.lower().strip()
    if method == "linear":
        return predict_linear(prices, horizon_days)
    if method == "gbm":
        return predict_gbm(prices, horizon_days, seed=seed)
    raise ValueError(f"unknown method {method!r}; expected 'gbm' or 'linear'")

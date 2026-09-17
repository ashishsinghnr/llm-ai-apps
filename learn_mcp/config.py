"""
config.py — Settings & environment loading for the stock-analysis MCP server
=============================================================================
Mirrors the repo's root ``config.py`` pattern: load a ``.env`` file once, expose
a small typed ``Settings`` object the rest of the package imports.

Env vars (see the repo root ``.env.example``):
    FINNHUB_API_KEY        API key for Finnhub (quotes / profile / fundamentals / news)
    HISTORICAL_PROVIDER    auto | finnhub | yfinance  (source for historical OHLCV)
    MCP_CACHE_TTL_SECONDS  in-memory cache TTL to respect Finnhub's free rate limit
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load the repo-root .env so the server picks up the same secrets file the rest
# of the samples use. ``find_dotenv`` walks up from CWD; being explicit is safer
# because the server is usually launched from an MCP client with an odd CWD.
_REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env")

# Where the watchlist resource is persisted (created lazily by storage.py).
DATA_DIR = Path(__file__).resolve().parent / "data"

_VALID_PROVIDERS = {"auto", "finnhub", "yfinance"}


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the server's configuration."""

    finnhub_api_key: str
    historical_provider: str  # auto | finnhub | yfinance
    cache_ttl_seconds: int
    finnhub_base_url: str = "https://finnhub.io/api/v1"

    @property
    def has_finnhub(self) -> bool:
        """True when a non-placeholder Finnhub key is configured."""
        key = self.finnhub_api_key.strip()
        return bool(key) and key not in {"...", "your-key-here"}


def load_settings() -> Settings:
    """Read env vars into a validated ``Settings`` instance."""
    provider = os.environ.get("HISTORICAL_PROVIDER", "auto").strip().lower()
    if provider not in _VALID_PROVIDERS:
        provider = "auto"

    try:
        ttl = int(os.environ.get("MCP_CACHE_TTL_SECONDS", "60"))
    except ValueError:
        ttl = 60

    return Settings(
        finnhub_api_key=os.environ.get("FINNHUB_API_KEY", ""),
        historical_provider=provider,
        cache_ttl_seconds=max(0, ttl),
    )


# A single shared instance is fine — the server is single-process.
settings = load_settings()


def _apply_ca_bundle() -> None:
    """Auto-apply the corporate-proxy CA bundle if one was generated.

    Imported lazily to avoid a circular import (certs imports DATA_DIR from here)
    and kept best-effort: any failure just leaves the default CA behaviour.
    """
    try:
        from . import certs

        certs.apply()
    except Exception:  # noqa: BLE001 — never let cert setup break startup
        pass


_apply_ca_bundle()

# Shown in tool/prompt output so learners always see the risk framing.
DISCLAIMER = (
    "⚠️ Educational use only. This is not financial advice. Statistical "
    "predictions are illustrative, ignore news/fundamentals shocks, and must "
    "not drive real trading decisions."
)

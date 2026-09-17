"""
storage.py — Watchlist persistence (the state behind the watchlist resource)
=============================================================================
A deliberately tiny JSON-file store. Its job is to give the MCP server a piece
of *mutable server-side state* so we can demonstrate the interplay between:

    • a Tool     (`manage_watchlist`)  that mutates state, and
    • a Resource (`watchlist://current`) that exposes the same state read-only.

Symbols are stored uppercased and de-duplicated, order preserved.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import DATA_DIR

_WATCHLIST_PATH = DATA_DIR / "watchlist.json"


def _read_raw() -> list[str]:
    if not _WATCHLIST_PATH.exists():
        return []
    try:
        data = json.loads(_WATCHLIST_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    if isinstance(data, list):
        return [str(s) for s in data]
    return []


def _write_raw(symbols: list[str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _WATCHLIST_PATH.write_text(json.dumps(symbols, indent=2))


def get_watchlist() -> list[str]:
    """Return the current watchlist (uppercased, de-duplicated, ordered)."""
    seen: dict[str, None] = {}
    for s in _read_raw():
        sym = s.strip().upper()
        if sym:
            seen.setdefault(sym, None)
    return list(seen.keys())


def add(symbol: str) -> list[str]:
    """Add a symbol; returns the updated watchlist."""
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("symbol is empty")
    wl = get_watchlist()
    if sym not in wl:
        wl.append(sym)
        _write_raw(wl)
    return wl


def remove(symbol: str) -> list[str]:
    """Remove a symbol (no error if absent); returns the updated watchlist."""
    sym = symbol.strip().upper()
    wl = [s for s in get_watchlist() if s != sym]
    _write_raw(wl)
    return wl


def clear() -> list[str]:
    """Empty the watchlist; returns the (empty) list."""
    _write_raw([])
    return []

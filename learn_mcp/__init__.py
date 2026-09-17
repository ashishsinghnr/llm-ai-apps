"""
learn_mcp — Advanced MCP Server for Financial Stock Analysis & Prediction
=========================================================================

A teaching-grade Model Context Protocol (MCP) server that exercises all three
MCP primitives:

    • Tools     — actions the LLM can invoke (quotes, indicators, prediction...)
    • Resources — read-only, URI-addressed data (watchlist, snapshots, config...)
    • Prompts   — reusable analysis workflow templates

Data layer is provider-abstracted:
    • Finnhub  — real-time quotes, company profile, fundamentals, news (needs API key)
    • yfinance — historical OHLCV fallback (free, no key) so indicators + prediction
                 keep working even on a free Finnhub tier.

Run the server over stdio:
    python -m learn_mcp.server
"""

__version__ = "0.1.0"

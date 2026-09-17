"""
smoketest.py — Exercise the server in-process (no subprocess, no client wiring)
===============================================================================
FastMCP exposes async introspection/dispatch methods (`list_tools`, `call_tool`,
`list_resources`, `read_resource`, `list_prompts`, `get_prompt`) — the same
surface an MCP client drives over stdio. Calling them directly is the quickest
way to confirm the server is wired correctly.

Structural checks (listing primitives, watchlist, config resource, prompts) run
with no network. Live-data checks (indicators/prediction) are best-effort and
print a note if offline or rate-limited.

Run:  venv/bin/python -m learn_mcp.smoketest
"""

from __future__ import annotations

import asyncio

from .server import mcp


def _line(title: str) -> None:
    print(f"\n{'─' * 4} {title} {'─' * (60 - len(title))}")


async def main() -> None:
    _line("TOOLS")
    tools = await mcp.list_tools()
    for t in tools:
        print(f"  • {t.name}: {(t.description or '').splitlines()[0]}")

    _line("RESOURCES")
    for r in await mcp.list_resources():
        print(f"  • {r.uri}: {r.description or ''}")
    # Templated resources (stock://{symbol}/...) are listed separately.
    for r in await mcp.list_resource_templates():
        print(f"  • {r.uriTemplate}: {r.description or ''}")

    _line("PROMPTS")
    for p in await mcp.list_prompts():
        args = ", ".join(a.name for a in (p.arguments or []))
        print(f"  • {p.name}({args})")

    _line("TOOL: manage_watchlist (no network)")
    print("  add AAPL ->", await mcp.call_tool("manage_watchlist", {"action": "add", "symbol": "AAPL"}))
    print("  add MSFT ->", await mcp.call_tool("manage_watchlist", {"action": "add", "symbol": "MSFT"}))
    print("  list     ->", await mcp.call_tool("manage_watchlist", {"action": "list"}))

    _line("RESOURCE: watchlist://current + config://providers")
    print("  watchlist ->", [c.content for c in await mcp.read_resource("watchlist://current")])
    print("  config    ->", [c.content for c in await mcp.read_resource("config://providers")])

    _line("PROMPT: analyze_ticker(AAPL)")
    got = await mcp.get_prompt("analyze_ticker", {"symbol": "AAPL"})
    print(" ", got.messages[0].content.text[:200], "...")

    _line("LIVE (best-effort): predict_price(AAPL) + compute_indicators(AAPL)")
    try:
        pred = await mcp.call_tool("predict_price", {"symbol": "AAPL", "horizon_days": 5, "seed": 42})
        print("  predict_price ->", pred)
        ind = await mcp.call_tool("compute_indicators", {"symbol": "AAPL"})
        print("  compute_indicators ->", ind)
    except Exception as exc:  # noqa: BLE001 — smoke test: report, don't fail
        print(f"  (skipped live check: {exc})")

    _line("cleanup")
    await mcp.call_tool("manage_watchlist", {"action": "clear"})
    print("  watchlist cleared")
    print("\n✅ smoke test complete")


if __name__ == "__main__":
    asyncio.run(main())

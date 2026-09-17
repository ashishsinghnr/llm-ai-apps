"""CrewAI Sample 05: Consuming an MCP Server (stock analysis + prediction)
=========================================================================
This example wires a CrewAI crew to the LOCAL MCP server we built in
`learn_mcp/`. CrewAI's `MCPServerAdapter` spawns the server as a stdio
subprocess and exposes ALL of its MCP tools (get_quote, get_fundamentals,
compute_indicators, predict_price, get_company_news, ...) as native CrewAI
tools — the agents then call them like any other tool.

Two agents, sequential:
  1. Equity Research Analyst — pulls raw data via the MCP tools.
  2. Investment Strategist    — synthesises a written analysis + recommendation.

Cross-venv detail (important):
  - This script runs in `venv-crewai`.
  - The MCP server needs `venv` (it has httpx/yfinance/mcp), so we launch it with
    the MAIN venv's python. The server self-loads the repo-root `.env`
    (FINNHUB_API_KEY) and auto-applies the corporate CA bundle, so no secrets
    need to be threaded through here.

Run:
  venv-crewai/bin/python crewai_samples/05_mcp_stock_analysis.py

Config knobs (below): TICKER and HORIZON_DAYS. The MCP predict_price tool now
accepts 1–252 trading days, so HORIZON_DAYS=126 (~6 months) also works — just
expect much wider uncertainty bands at long horizons.
"""
import os
from pathlib import Path

from config import get_crew_llm
from crewai import Agent, Task, Crew, Process
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

# ── What to analyse ──────────────────────────────────────────────────────────
TICKER = "CSCO"
HORIZON_DAYS = 9          # quantitative forecast horizon (1–252). ~126 ≈ 6 months.

# ── Locate the repo + the MAIN venv's python (to launch the MCP server) ───────
REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_PYTHON = REPO_ROOT / "venv" / "bin" / "python"

# StdioServerParameters == exactly how the MCP client spawns a stdio server:
#   command + args form the subprocess; cwd lets `-m learn_mcp.server` import the
#   package and find the repo-root .env.
server_params = StdioServerParameters(
    command=str(MCP_PYTHON),
    args=["-m", "learn_mcp.server"],
    cwd=str(REPO_ROOT),
    env=os.environ.copy(),
)

llm = get_crew_llm(temperature=0)


def build_crew(mcp_tools) -> Crew:
    """Build the 2-agent crew, giving the analyst the MCP tools."""
    analyst = Agent(
        role="Equity Research Analyst",
        goal=(
            f"Gather complete, accurate market data for {TICKER} using the MCP "
            "tools. Never invent numbers — every figure must come from a tool call."
        ),
        backstory=(
            "A meticulous sell-side analyst who always pulls the live quote, "
            "fundamentals, technical indicators, recent news, and the statistical "
            "price forecast before forming any view."
        ),
        llm=llm,
        tools=mcp_tools,          # all MCP server tools, exposed as CrewAI tools
        verbose=True,
    )

    strategist = Agent(
        role="Investment Strategist",
        goal=f"Turn the analyst's raw data on {TICKER} into a clear, structured view.",
        backstory=(
            "A portfolio strategist who weighs technicals against valuation, treats "
            "statistical forecasts as ranges (not point bets), and always states risks "
            "and an educational disclaimer."
        ),
        llm=llm,
        verbose=True,
    )

    gather = Task(
        description=(
            f"Collect a full data set for {TICKER}:\n"
            f"1. Latest quote (get_quote).\n"
            f"2. Fundamentals — P/E, EPS, 52-week range, margins, beta (get_fundamentals).\n"
            f"3. Technical indicators over ~180 days — SMA/EMA/RSI/MACD/Bollinger and the "
            f"rule-based signal (compute_indicators).\n"
            f"4. A {HORIZON_DAYS}-day price forecast with BOTH methods: call "
            f"predict_price with method='gbm' (seed=42) and again with method='linear', "
            f"horizon_days={HORIZON_DAYS}.\n"
            f"5. Company news from the last 7 days (get_company_news).\n"
            "Report every figure you retrieved, clearly labelled. Do not analyse yet."
        ),
        expected_output=(
            "A structured dump of the retrieved data: quote, fundamentals, indicator "
            "values + signal, both forecasts (expected/low/high/prob-up + assumptions), "
            "and the top news headlines."
        ),
        agent=analyst,
    )

    report = Task(
        description=(
            f"Using ONLY the analyst's retrieved data, write a detailed analysis of "
            f"{TICKER}. Structure it as:\n"
            "  • Snapshot — price, day move, where it sits in the 52-week range.\n"
            "  • Technical picture — trend from the moving averages, RSI, MACD, "
            "Bollinger; what the rule-based signal says.\n"
            "  • Fundamental read — valuation (P/E, P/B) and quality (margins, ROE).\n"
            f"  • {HORIZON_DAYS}-day forecast — compare the GBM and linear results; "
            "explain what the RANGE means and why the two models may disagree; be explicit "
            "that the models ignore news/earnings.\n"
            "  • Catalysts & risks — from the news and fundamentals.\n"
            "  • Verdict — a clear BUY / HOLD / SELL with the top 3 reasons.\n"
            "End with the educational disclaimer. This is not financial advice."
        ),
        expected_output=(
            "A well-formatted markdown report with the six sections above and a clear "
            "final BUY/HOLD/SELL verdict plus disclaimer."
        ),
        agent=strategist,
        context=[gather],         # strategist sees the analyst's output
    )

    return Crew(
        agents=[analyst, strategist],
        tasks=[gather, report],
        process=Process.sequential,
        verbose=True,
    )


if __name__ == "__main__":
    print(f"Launching MCP server via {MCP_PYTHON} and analysing {TICKER} "
          f"({HORIZON_DAYS}-day forecast)…\n")
    # The `with` block keeps the MCP stdio subprocess alive for the crew's run
    # and tears it down cleanly afterwards.
    with MCPServerAdapter(server_params) as mcp_tools:
        print("MCP tools available to the crew:",
              ", ".join(t.name for t in mcp_tools), "\n")
        crew = build_crew(mcp_tools)
        result = crew.kickoff()
        print("\n" + "=" * 70 + "\n=== FINAL REPORT ===\n" + "=" * 70)
        print(result.raw)

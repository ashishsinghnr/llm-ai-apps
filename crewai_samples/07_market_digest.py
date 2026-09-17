"""CrewAI Sample 07: Market-Digest Loop (prove-it-manually step)
================================================================
A real self-improving loop over the learn_mcp/ stock server, built the way the
"loops that survive in production" advice prescribes: **prove by hand → harden →
automate.** THIS file is the *prove-by-hand* stage — it runs once, on demand.
Cron/scheduling comes later, only after this is reliable.

It assembles the loop out of the parts that actually matter:

  • GOAL      — a per-ticker BUY/HOLD/SELL call with price + forecast.
  • ACT       — a cheap analyst agent gathers data via the MCP tools.
  • VERIFY    — an OBJECTIVE code gate (`verify_call`) checks the structured
                output. This is the heart: the check is pure Python, so the
                agent can't "grade its own homework."
  • STATE     — on failure the gate returns feedback; CrewAI feeds it back into
                the retry (the agent sees what was wrong).
  • STOP      — `guardrail_max_retries` caps iterations; success also stops.

Economics (the part the demos skip): we track **cost per accepted change** —
total $ ÷ tickers that passed the gate — and the accept rate. Below ~50%
accept, a loop costs more than it saves.

Model routing: the analyst runs on a CHEAP model because the verifier is free
code (cheap maker + strict-but-free checker).

Run (prove step):
  venv-crewai/bin/python crewai_samples/07_market_digest.py
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from config import get_crew_llm, NERD_API_TOKEN, NERD_BASE_URL
from crewai import Agent, Task, Crew, Process, TaskOutput
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters
from pydantic import BaseModel, Field

# ── Config ───────────────────────────────────────────────────────────────────
WATCHLIST = ["CSCO", "MSFT"]      # small on purpose for the prove step
ANALYST_MODEL = "gpt-5-mini"      # cheap maker; the gate is free code
MAX_RETRIES = 3                   # stop condition (iteration cap)
MAX_RATIONALE_CHARS = 240         # objective conciseness gate

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_PYTHON = REPO_ROOT / "venv" / "bin" / "python"
_FALLBACK_PRICING = {"gpt-5-mini": (0.25, 2.0), "gpt-5": (1.25, 10.0)}


# ── The structured call the agent must produce (objective to verify) ──────────
class TickerCall(BaseModel):
    symbol: str
    current_price: float = Field(description="Latest quote price (>0)")
    signal: Literal["BUY", "HOLD", "SELL"]
    forecast_low: float = Field(description="Low end of the 9-day forecast band")
    forecast_high: float = Field(description="High end of the 9-day forecast band")
    rationale: str = Field(description=f"≤{MAX_RATIONALE_CHARS} chars, cite the technical signal")


# ── VERIFY: the objective gate (pure code, no LLM) ────────────────────────────
def verify_call(call: TickerCall | None) -> list[str]:
    """Return a list of defects. Empty list == passes the gate."""
    if call is None:
        return ["no structured output produced"]
    d: list[str] = []
    if call.current_price <= 0:
        d.append("current_price must be > 0")
    if call.forecast_low >= call.forecast_high:
        d.append("forecast_low must be < forecast_high")
    elif not (call.forecast_low <= call.current_price <= call.forecast_high):
        d.append("current_price should sit inside the forecast band")
    if not call.rationale.strip():
        d.append("rationale is empty")
    elif len(call.rationale) > MAX_RATIONALE_CHARS:
        d.append(f"rationale is {len(call.rationale)} chars; keep it ≤ {MAX_RATIONALE_CHARS}")
    return d


def digest_guardrail(output: "TaskOutput"):
    """CrewAI guardrail: (True, output) to accept, (False, feedback) to retry."""
    defects = verify_call(output.pydantic)
    if defects:
        return (False, "Fix these before returning: " + "; ".join(defects))
    return (True, output)


# ── Cost tracking + cost-per-accepted-change ──────────────────────────────────
@dataclass(frozen=True, slots=True)
class Ledger:
    total_cost: float = 0.0
    accepted: int = 0
    rejected: int = 0

    def add(self, cost: float, ok: bool) -> "Ledger":
        return Ledger(self.total_cost + cost,
                      self.accepted + (1 if ok else 0),
                      self.rejected + (0 if ok else 1))

    @property
    def cost_per_accepted(self) -> float | None:
        return self.total_cost / self.accepted if self.accepted else None

    @property
    def accept_rate(self) -> float:
        n = self.accepted + self.rejected
        return self.accepted / n if n else 0.0


def fetch_pricing() -> dict[str, tuple[float, float]]:
    try:
        rows = httpx.get(NERD_BASE_URL.rstrip("/") + "/models",
                         headers={"Authorization": f"Bearer {NERD_API_TOKEN}"}, timeout=15).json()
        p = {m["value"]: (m["cost_info"]["input_token_cost"], m["cost_info"]["output_token_cost"])
             for m in rows if m.get("value") and (m.get("cost_info") or {}).get("input_token_cost") is not None}
        return p or _FALLBACK_PRICING
    except Exception:
        return _FALLBACK_PRICING


def price_usage(usage, model: str, pricing: dict) -> float:
    in_rate, out_rate = pricing.get(model, _FALLBACK_PRICING.get(model, (0.0, 0.0)))
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    return prompt / 1e6 * in_rate + completion / 1e6 * out_rate


# ── MCP server (same stdio server as samples 05/06) ──────────────────────────
server_params = StdioServerParameters(
    command=str(MCP_PYTHON), args=["-m", "learn_mcp.server"],
    cwd=str(REPO_ROOT), env=os.environ.copy(),
)


def build_task(agent: Agent) -> Task:
    return Task(
        description=(
            "For ticker {symbol}: call compute_indicators and predict_price "
            "(method='gbm', horizon_days=9, seed=42) and get_quote via your tools, "
            "then return a TickerCall. `current_price` = the latest quote; "
            "`forecast_low`/`forecast_high` = the GBM low/high band; `signal` = the "
            f"technical BUY/HOLD/SELL; `rationale` ≤ {MAX_RATIONALE_CHARS} chars citing "
            "the RSI/MACD/trend that drove the call. Use real tool numbers only."
        ),
        expected_output="A TickerCall with real, tool-sourced numbers.",
        agent=agent,
        output_pydantic=TickerCall,
        guardrail=digest_guardrail,       # VERIFY gate
        guardrail_max_retries=MAX_RETRIES,  # STOP condition
    )


def main() -> None:
    pricing = fetch_pricing()
    print(f"Market-digest loop (prove step) — watchlist={WATCHLIST}, "
          f"analyst={ANALYST_MODEL}, cap={MAX_RETRIES} retries\n")

    ledger = Ledger()
    digest: list[TickerCall] = []
    failures: list[tuple[str, str]] = []

    with MCPServerAdapter(server_params) as mcp_tools:
        analyst = Agent(
            role="Equity Analyst",
            goal="Produce a verified BUY/HOLD/SELL call for a ticker using the MCP tools.",
            backstory="You pull real quotes, indicators, and forecasts; you never invent numbers.",
            llm=get_crew_llm(model=ANALYST_MODEL, temperature=0),
            tools=mcp_tools, verbose=False,
        )
        task = build_task(analyst)
        crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential, verbose=False)

        for sym in WATCHLIST:
            print(f"── {sym} …")
            try:
                result = crew.kickoff(inputs={"symbol": sym})
                call = result.pydantic
                defects = verify_call(call)          # belt-and-suspenders re-check
                ok = not defects
                cost = price_usage(result.token_usage, ANALYST_MODEL, pricing)
                ledger = ledger.add(cost, ok)
                if ok:
                    digest.append(call)
                    print(f"   ✅ {call.signal}  ${call.current_price}  "
                          f"band [{call.forecast_low}, {call.forecast_high}]  (${cost:.5f})")
                else:
                    failures.append((sym, "; ".join(defects)))
                    print(f"   ❌ gate rejected: {defects}  (${cost:.5f})")
            except Exception as exc:  # guardrail retries exhausted, etc.
                ledger = ledger.add(0.0, False)
                failures.append((sym, str(exc)[:120]))
                print(f"   ❌ failed after {MAX_RETRIES} retries: {str(exc)[:120]}")

    # ── The digest ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60 + "\n📊 MARKET DIGEST\n" + "=" * 60)
    for c in digest:
        print(f"  {c.symbol:6} {c.signal:4}  ${c.current_price:>8}   9d band ${c.forecast_low}–${c.forecast_high}")
        print(f"         {c.rationale}")
    for sym, why in failures:
        print(f"  {sym:6} —— rejected: {why}")

    # ── Loop economics (the metric that matters) ───────────────────────────────
    print("\n" + "=" * 60 + "\n💸 LOOP ECONOMICS\n" + "=" * 60)
    print(f"  total cost           : ${ledger.total_cost:.5f}")
    print(f"  accepted / rejected  : {ledger.accepted} / {ledger.rejected}")
    print(f"  accept rate          : {ledger.accept_rate * 100:.0f}%"
          f"  {'✅' if ledger.accept_rate >= 0.5 else '⚠️ below 50% — loop costs more than it saves'}")
    cpa = ledger.cost_per_accepted
    print(f"  COST PER ACCEPTED    : {'$%.5f' % cpa if cpa is not None else 'n/a (nothing accepted)'}")
    print("\n(prove step done. next: harden — tighten the gate & add monitoring; "
          "then automate — wrap in cron once reliable.)")


if __name__ == "__main__":
    main()

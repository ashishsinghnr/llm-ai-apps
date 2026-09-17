"""CrewAI Sample 06: Cost-Aware Crew (Inference Economics)
=========================================================
Sample 05 ran BOTH agents on the expensive model (gpt-5) — the classic
"use the biggest model for everything" anti-pattern. This sample applies the
four pillars of the `cost-aware-llm-pipeline` skill to the SAME stock-analysis
crew and prints a real before/after cost comparison:

  1. MODEL ROUTING     — the data-gathering agent (lots of tool calls, little
                         judgement) runs on a cheap model (gpt-5-mini); the
                         synthesis agent (the hard reasoning) runs on gpt-5.
  2. COST TRACKING     — an immutable CostTracker priced from the gateway's OWN
                         /models cost_info, with a hard budget limit.
  3. RETRY (narrow)    — reused from config.get_crew_llm's proxy setup; we never
                         retry on auth/validation errors (that just burns spend).
  4. PROMPT CACHING    — surfaced honestly: the NERD proxy is OpenAI-compatible,
                         so caching is AUTOMATIC (no manual cache_control like
                         Anthropic). We read `cached_prompt_tokens` to prove it
                         happened and credit the savings.

Why two staged single-agent crews instead of one 2-agent crew? CrewAI reports
token usage at the CREW level, not per-agent. Running each agent as its own
crew lets us attribute tokens to the exact model that produced them — which is
what makes the before/after comparison honest.

Run:
  venv-crewai/bin/python crewai_samples/06_cost_aware_crew.py
"""
import os
from dataclasses import dataclass
from pathlib import Path

import httpx
from config import get_crew_llm, NERD_API_TOKEN, NERD_BASE_URL
from crewai import Agent, Task, Crew, Process
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

# ── Config ───────────────────────────────────────────────────────────────────
TICKER = "CSCO"
HORIZON_DAYS = 9
BUDGET_USD = 0.25                 # hard ceiling for this pipeline run

# Pillar 1 — model routing. Cheap model for tool-heavy gathering, strong model
# for synthesis. Both are OpenAI-family so config's `openai/` proxy path works.
GATHERER_MODEL = "gpt-5-mini"     # ~5x cheaper than gpt-5, both input & output
STRATEGIST_MODEL = "gpt-5"

# Assumed discount on a cached input token vs a fresh one. Provider-dependent;
# the infographic's "cache HIT = 10% cost" implies ~90% off. Documented here so
# the number in the report is never mistaken for an exact bill.
CACHE_DISCOUNT = 0.10             # cached input billed at 10% of full price

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_PYTHON = REPO_ROOT / "venv" / "bin" / "python"

# Fallback pricing ($/1M tokens) if the gateway's /models endpoint is unreachable.
_FALLBACK_PRICING = {"gpt-5": (1.25, 10.0), "gpt-5-mini": (0.25, 2.0)}


# ── Pillar 2 — cost tracking (immutable) ──────────────────────────────────────
@dataclass(frozen=True, slots=True)
class CostRecord:
    """One priced LLM stage."""
    stage: str
    model: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass(frozen=True, slots=True)
class CostTracker:
    budget_limit: float = BUDGET_USD
    records: tuple[CostRecord, ...] = ()

    def add(self, record: CostRecord) -> "CostTracker":
        return CostTracker(self.budget_limit, (*self.records, record))

    @property
    def total_cost(self) -> float:
        return sum(r.cost_usd for r in self.records)

    @property
    def over_budget(self) -> bool:
        return self.total_cost > self.budget_limit


def fetch_pricing() -> dict[str, tuple[float, float]]:
    """Build {model: (input$/1M, output$/1M)} from the gateway's own /models.

    The gateway is the source of truth for price — a nice illustration of the
    'AI Gateway' concept (#4): one control plane that also reports cost.
    """
    try:
        rows = httpx.get(
            NERD_BASE_URL.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {NERD_API_TOKEN}"},
            timeout=15,
        ).json()
        pricing = {}
        for m in rows:
            c = m.get("cost_info") or {}
            if m.get("value") and c.get("input_token_cost") is not None:
                pricing[m["value"]] = (c["input_token_cost"], c["output_token_cost"])
        return pricing or _FALLBACK_PRICING
    except Exception:
        return _FALLBACK_PRICING


def price_stage(stage: str, model: str, usage, pricing: dict) -> CostRecord:
    """Price one crew run's token usage under a given model's rates.

    Cost = fresh_input·in_rate + cached_input·in_rate·CACHE_DISCOUNT
           + completion·out_rate.  (OpenAI folds reasoning tokens into
    completion_tokens, so they are already counted.)
    """
    in_rate, out_rate = pricing.get(model, _FALLBACK_PRICING.get(model, (0.0, 0.0)))
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    cached = int(getattr(usage, "cached_prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)

    fresh = max(prompt - cached, 0)
    input_cost = (fresh + cached * CACHE_DISCOUNT) / 1e6 * in_rate
    output_cost = completion / 1e6 * out_rate
    return CostRecord(stage, model, prompt, cached, completion, input_cost + output_cost)


def naive_cost(usage, model: str, pricing: dict) -> float:
    """What this stage's tokens would cost priced entirely at `model`'s rate,
    with NO cache credit — used to build the all-gpt-5 baseline."""
    in_rate, out_rate = pricing.get(model, _FALLBACK_PRICING.get(model, (0.0, 0.0)))
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    return prompt / 1e6 * in_rate + completion / 1e6 * out_rate


# ── MCP server params (same server as sample 05) ─────────────────────────────
server_params = StdioServerParameters(
    command=str(MCP_PYTHON),
    args=["-m", "learn_mcp.server"],
    cwd=str(REPO_ROOT),
    env=os.environ.copy(),
)


def run_gatherer(mcp_tools) -> tuple[str, object]:
    """Stage 1: cheap model + MCP tools gather raw data. Returns (text, usage)."""
    analyst = Agent(
        role="Equity Data Gatherer",
        goal=f"Retrieve complete market data for {TICKER} using the MCP tools; never guess.",
        backstory="A fast, tool-driven data puller. You call tools and report raw numbers.",
        llm=get_crew_llm(model=GATHERER_MODEL, temperature=0),
        tools=mcp_tools,
        verbose=False,
    )
    task = Task(
        description=(
            f"Gather for {TICKER}: quote (get_quote), fundamentals (get_fundamentals), "
            f"~180d indicators + signal (compute_indicators), a {HORIZON_DAYS}-day forecast "
            f"with BOTH method='gbm' (seed=42) and method='linear' (predict_price), and "
            f"last-7-day news (get_company_news). Report every retrieved figure, labelled."
        ),
        expected_output="A labelled dump of quote, fundamentals, indicators+signal, both forecasts, news.",
        agent=analyst,
    )
    crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential, verbose=False)
    out = crew.kickoff()
    return out.raw, out.token_usage


def run_strategist(gathered: str) -> tuple[str, object]:
    """Stage 2: strong model synthesises the report (no tools needed)."""
    strategist = Agent(
        role="Investment Strategist",
        goal=f"Turn the gathered {TICKER} data into a clear, structured view.",
        backstory="A portfolio strategist who weighs technicals vs valuation and treats forecasts as ranges.",
        llm=get_crew_llm(model=STRATEGIST_MODEL, temperature=0),
        verbose=False,
    )
    task = Task(
        description=(
            f"Using ONLY this gathered data, write a detailed {TICKER} analysis with sections: "
            f"Snapshot, Technical picture, Fundamental read, {HORIZON_DAYS}-day forecast (compare GBM "
            f"vs linear; explain the RANGE; note models ignore news/earnings), Catalysts & risks, and "
            f"a clear BUY/HOLD/SELL verdict with top-3 reasons. End with an educational disclaimer.\n\n"
            f"GATHERED DATA:\n{gathered}"
        ),
        expected_output="A markdown report with those sections and a final BUY/HOLD/SELL + disclaimer.",
        agent=strategist,
    )
    crew = Crew(agents=[strategist], tasks=[task], process=Process.sequential, verbose=False)
    out = crew.kickoff()
    return out.raw, out.token_usage


def _fmt_usage(u) -> str:
    return (f"prompt={getattr(u,'prompt_tokens',0)} "
            f"(cached={getattr(u,'cached_prompt_tokens',0)}) "
            f"completion={getattr(u,'completion_tokens',0)} "
            f"reasoning={getattr(u,'reasoning_tokens',0)}")


if __name__ == "__main__":
    pricing = fetch_pricing()
    print(f"Cost-aware pipeline for {TICKER}  |  budget ${BUDGET_USD:.2f}")
    print(f"  routing: gather→{GATHERER_MODEL} (${pricing.get(GATHERER_MODEL)}), "
          f"synth→{STRATEGIST_MODEL} (${pricing.get(STRATEGIST_MODEL)}) per 1M in/out\n")

    with MCPServerAdapter(server_params) as mcp_tools:
        print("Stage 1/2 — gathering (cheap model)…")
        gathered, u_gather = run_gatherer(mcp_tools)
        print("   ", _fmt_usage(u_gather))
        print("Stage 2/2 — synthesising (strong model)…")
        report, u_synth = run_strategist(gathered)
        print("   ", _fmt_usage(u_synth))

    # Pillar 2 — price the routed run from the gateway's own rates.
    tracker = CostTracker()
    tracker = tracker.add(price_stage("gather", GATHERER_MODEL, u_gather, pricing))
    tracker = tracker.add(price_stage("synth", STRATEGIST_MODEL, u_synth, pricing))
    routed = tracker.total_cost

    # Baseline — the same token workloads, but everything on gpt-5, no cache credit.
    baseline = (naive_cost(u_gather, STRATEGIST_MODEL, pricing)
                + naive_cost(u_synth, STRATEGIST_MODEL, pricing))
    cached_total = (getattr(u_gather, "cached_prompt_tokens", 0)
                    + getattr(u_synth, "cached_prompt_tokens", 0))

    print("\n" + "=" * 68 + "\n=== FINAL REPORT ===\n" + "=" * 68)
    print(report)

    print("\n" + "=" * 68 + "\n=== COST COMPARISON ===\n" + "=" * 68)
    for r in tracker.records:
        print(f"  {r.stage:7} {r.model:12} ${r.cost_usd:.6f}   "
              f"(prompt {r.prompt_tokens}, cached {r.cached_tokens}, out {r.completion_tokens})")
    print("-" * 68)
    saved = baseline - routed
    pct = (saved / baseline * 100) if baseline else 0.0
    print(f"  Baseline (all {STRATEGIST_MODEL}, no cache): ${baseline:.6f}")
    print(f"  Cost-aware (routed + cache)        : ${routed:.6f}")
    print(f"  Saved                              : ${saved:.6f}  ({pct:.1f}% cheaper)")
    print(f"  Cache hits credited                : {cached_total} tokens @ {int((1-CACHE_DISCOUNT)*100)}% off")
    print(f"  Budget ${BUDGET_USD:.2f} → {'⚠️ OVER BUDGET' if tracker.over_budget else '✅ within budget'}"
          f" (used ${routed:.4f})")

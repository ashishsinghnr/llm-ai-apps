---
title: "MCP, Mentally: The Model Context Protocol Explained Through Building a Stock-Analysis Server"
published: false
description: "A concepts-first tour of the Model Context Protocol — the three primitives, the transport underneath, why 'write once, any client uses it' matters, tokens as the unit of cost, and where MCP sits next to A2A and AHP."
tags: ai, mcp, llm, python
---

Everyone's building AI agents. Far fewer can explain what happens on the wire when an agent "uses a tool." I spent a couple of weeks building an **MCP server** for stock analysis and prediction — and the real payoff wasn't the server, it was finally having *mental models* for how modern LLM tooling fits together.

This post is those mental models. Not a copy-paste tutorial — the way to *think* about the Model Context Protocol so the code writes itself.

## The one-sentence model: USB-C for AI

Before MCP, every app wired every model to every tool by hand — an N×M mess. MCP flips it: you expose a capability **once**, behind a standard interface, and **any** MCP-aware client (Claude Desktop, Claude Code, an IDE, a CrewAI agent) can use it. That's the whole pitch: *USB-C for AI tools.* One plug, many devices.

Everything below is a consequence of taking that idea seriously.

## The three primitives (and who's in control)

MCP servers expose exactly three kinds of things. The trick to remembering them is asking **who decides to use it**:

| Primitive | Mental model | Who initiates |
|---|---|---|
| **Tools** | Functions the model can *call* | The **model** (autonomously) |
| **Resources** | Files the app can *read* | The **application** |
| **Prompts** | Reusable workflow templates | The **user** (picks one) |

In my stock server that became **10 tools, 5 resources, 4 prompts**:

```python
# TOOL — the model decides to call this mid-reasoning
@mcp.tool()
async def predict_price(symbol: str, horizon_days: int = 5, method: str = "gbm") -> dict:
    """Forecast a price via Monte Carlo GBM or a linear trend."""
    ...

# RESOURCE — the app loads this into context by URI (note the {template})
@mcp.resource("stock://{symbol}/snapshot")
async def snapshot(symbol: str) -> dict:
    ...

# PROMPT — the user picks this from a menu; it orchestrates the tools
@mcp.prompt(title="Analyze a ticker")
def analyze_ticker(symbol: str) -> str:
    return f"Read stock://{symbol}/snapshot, run compute_indicators, then predict_price..."
```

The distinction that trips people up: **tools are model-controlled, resources are app-controlled.** A tool is "the model *chose* to fetch a quote." A resource is "the app decided this ticker snapshot should be in context." Same data, different control flow — and that control flow is the design decision.

## Under the hood: it's just JSON-RPC over a pipe

Here's the part most tutorials skip, and the part that makes you sound like you *actually* know MCP.

When a client "connects" to a local MCP server, it **spawns your server as a subprocess** and talks to it over **stdio** — two anonymous OS pipes:

```
┌────────────┐   stdin  (client → server)   ┌──────────────┐
│   Client   │ ───────────────────────────► │  MCP server  │
│ (Claude    │ ◄─────────────────────────── │  (your code) │
│  Code)     │   stdout (server → client)   │              │
└────────────┘   stderr → logs only ───────►└──────────────┘
```

The messages are **JSON-RPC 2.0** — the same envelope format the Language Server Protocol uses. Requests have an `id` and expect a reply; notifications don't. Framing on stdio is dead simple: **one JSON object per line, UTF-8, flushed immediately.**

This yields *the* rule of stdio MCP servers:

> **stdout is the protocol channel. Never print to it.**

A stray `print()` injects garbage into the JSON-RPC stream and breaks the session. In my server that meant routing all logging to **stderr** — and I got bitten by a subtler version: the HTTP client was logging request URLs at INFO, which leaked my **API token** into the logs. Fix was two lines:

```python
logging.basicConfig(stream=sys.stderr)          # logs never touch stdout
logging.getLogger("httpx").setLevel(logging.WARNING)  # and never leak the token
```

**Remote servers** swap the pipe for the network: the **Streamable HTTP** transport carries the same JSON-RPC over an HTTP endpoint, using **Server-Sent Events** for the server→client stream and an `Mcp-Session-Id` header to keep a stateful session across requests. The message layer is byte-for-byte identical — only transport layers 1–2 change. That's the elegance: local and remote servers are the same server.

## The payoff: write once, any client uses it

The abstraction earns its keep the moment a *second* client shows up. My server was built for Claude Code, but I never wrote a line of glue to also use it from a **CrewAI multi-agent crew**:

```python
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

params = StdioServerParameters(command="python", args=["-m", "learn_mcp.server"])
with MCPServerAdapter(params) as tools:      # spawns the server, exposes its tools
    analyst = Agent(role="Research Analyst", tools=tools, ...)
```

`MCPServerAdapter` spawns the exact same server and turns its tools into native CrewAI tools. A *Research Analyst* agent gathers data through my MCP tools; a *Strategist* agent synthesizes a report. I didn't rewrite anything — **the protocol is the integration.** That's the N×M collapse made real: one server, consumed by a completely different agent framework, for free.

## Tokens are the unit of cost

Once agents call your tools autonomously, cost stops being an afterthought. The mental model here is blunt: **tokens are the unit of cost, and the biggest model for every call is the amateur move.**

Three levers, applied to my two-agent crew:

1. **Model routing** — the *gatherer* agent (lots of tool calls, little judgment) runs on a cheap model; the *strategist* (hard reasoning) runs on the strong one.
2. **Prompt caching** — long, repeated system prompts get cached instead of re-billed on every call. In one run, ~4,200 tokens came back as cache hits.
3. **Budget tracking** — an immutable cost tracker priced from the gateway's own rates, with a hard ceiling.

The result, measured on the *same* workload:

```
Baseline (everything on the expensive model): $0.0745
Cost-aware (routed + cache credit)          : $0.0409
                                              → 45% cheaper
```

Same output quality, ~45% less spend, from *one* reroute plus caching. At scale that's the difference between a demo and a product.

A non-obvious lesson from the numbers: **output tokens dominate.** The strategist's ~3,000 output tokens on the pricey model cost more than the *entire* data-gathering stage. If you're optimizing cost, look at output length before anything else.

## Where MCP sits: MCP vs A2A vs AHP

The last mental model is the map. MCP is one of three protocols solving *different* connection problems — they compose, they don't compete:

```
        ┌─────────────── AHP (Microsoft) ───────────────┐
        │  many client UIs ↔ one synchronized session   │   "how do 3 UIs share
        │                                                │    one live view?"
   IDE / Web / CLI clients
        │
   Agent Host / session server ──── A2A (Google) ────►  other agents
        │                           agent ↔ agent        "how do agents
        │                                                 delegate to peers?"
        ▼
   MCP (Anthropic): agent ↔ tools/data
   "how does one agent reach a capability?"   ← what you build
```

- **MCP** — agent ↔ **tools/data**. Request→response. Model-facing. *(This post.)*
- **A2A** — agent ↔ **agent**. Peer delegation and interop across frameworks.
- **AHP** — session server ↔ **client UIs**. Subscribe→state-stream, multi-client, with *write-ahead reconciliation* so several clients converge on one view. UI-facing.

I built a tiny AHP simulation too, and the contrast crystallized it: MCP calls are stateless request/response; AHP is a live, reconciled, shared **state tree**. A real AHP host would run MCP servers *underneath* and relay them to its clients. Different layers of the same stack.

The interview-ready soundbite: **"MCP is how the agent reaches tools; A2A is how agents reach each other; AHP is how many clients share one live view of the session."**

## Takeaways

- **MCP = USB-C for AI.** Expose a capability once; any client uses it. That single idea explains every design choice.
- **Three primitives, split by control:** tools (model), resources (app), prompts (user).
- **It's JSON-RPC over a pipe.** stdout is sacred — log to stderr, and watch for tokens leaking into logs.
- **The protocol is the integration.** My Claude Code server became a CrewAI tool with zero glue.
- **Tokens are the unit of cost.** Route by complexity, cache prompts, track a budget — ~45% saved, quality intact.
- **Know the map.** MCP (tools) · A2A (agents) · AHP (clients) — complementary layers.

MCP is genuinely simple once you stop thinking of it as a framework and start thinking of it as a *contract*. Build one small server end-to-end and the whole agent ecosystem suddenly reads like a sentence.

*Next up: proving with evals that the cheap-model routing didn't quietly degrade quality — because "you can't ship what you can't measure."*
```

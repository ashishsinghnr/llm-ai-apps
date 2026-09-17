# 04 — MCP and AHP (Protocol Layer)

Very few candidates have *written* an MCP server. You have one with all three
primitives, consumed by a real crew. This is your strongest differentiator.

---

## MCP in one paragraph

> Model Context Protocol standardizes how an LLM application connects to tools
> and data. Before MCP, every agent framework had its own tool format, so an
> integration written for LangChain didn't work in Claude Desktop. MCP is the
> USB-C analogy: write the server once, any MCP client can use it. Transport is
> JSON-RPC over stdio (local subprocess) or HTTP/SSE (remote).

## The three primitives — and who controls each

This distinction is the question that separates "read the docs" from "built one."

| Primitive | Controlled by | Analogy | Yours |
|---|---|---|---|
| **Tools** | the **model** | POST — action with side effects | `get_quote`, `compute_indicators`, `predict_price`, `manage_watchlist` |
| **Resources** | the **application** | GET — read-only, URI-addressed | `watchlist://current`, `stock://{symbol}/snapshot`, `market://status` |
| **Prompts** | the **user** | a slash command / template | `analyze_ticker`, `compare_tickers`, `portfolio_review` |

> Tools are model-invoked — the LLM decides. Resources are app-fetched — the client
> decides what to put in context. Prompts are user-triggered workflows. Most
> servers only implement tools, which wastes the other two: a resource doesn't
> need to burn a tool-call round-trip, and a prompt is where you put the multi-step
> expertise so the user doesn't have to prompt-engineer it themselves.

## Your server

**File:** [learn_mcp/server.py](../../learn_mcp/server.py) — 10 tools, 5 resources, 4 prompts.

```python
@mcp.tool()
async def compute_indicators(symbol: str, days: int = 180) -> dict: ...

@mcp.resource("stock://{symbol}/snapshot", mime_type="application/json")
async def snapshot_resource(symbol: str) -> dict: ...

@mcp.prompt(title="Analyze a ticker")
def analyze_ticker(symbol: str) -> str: ...
```

**Module layout — and why it's split this way:**

| Module | Role | Testable without network? |
|---|---|---|
| `server.py` | FastMCP wiring only — registers primitives | — |
| `data.py` | Provider abstraction: async Finnhub + yfinance fallback + TTL cache | no |
| `indicators.py` | Pure functions: SMA/EMA/RSI/MACD/Bollinger | ✅ yes |
| `prediction.py` | Linear trend + Monte Carlo GBM | ✅ yes |
| `storage.py` | Watchlist JSON persistence | ✅ yes |

Tests cover the pure math only (`learn_mcp/tests/`) — deliberate: the math is
where bugs are silent and the network is where tests are flaky.

## Three engineering decisions to talk about

**1. Provider fallback driven by a real constraint.**
> Finnhub's free tier doesn't serve historical candles, but indicators and
> forecasting both need a price series. So Finnhub handles quotes/profile/
> fundamentals/news, and yfinance (free, no key) handles history — switchable via
> `HISTORICAL_PROVIDER=auto|finnhub|yfinance`. Degradation is *partial and
> documented*: with no key at all, indicators and prediction still work.

**2. Async hygiene.**
> Finnhub calls are async via httpx. yfinance is blocking, so it runs through
> `anyio.to_thread` — a blocking call in an async MCP handler stalls the event
> loop and every concurrent request behind it.

**3. TLS interception, solved properly.**
> Behind a corporate TLS-inspecting proxy, yfinance's `curl_cffi` client rejects
> the chain because its bundled CA list lacks the corporate root.
> `python -m learn_mcp.certs` builds a bundle from certifi + the macOS keychain,
> and `config.py` auto-applies it. **I never disabled verification** — that's the
> tempting one-line fix that silently ends TLS.

## Consuming MCP from an agent framework

**File:** [crewai_samples/05_mcp_stock_analysis.py](../../crewai_samples/05_mcp_stock_analysis.py)

```python
server_params = StdioServerParameters(
    command=str(MCP_PYTHON),          # the MAIN venv's python
    args=["-m", "learn_mcp.server"],
    cwd=str(REPO_ROOT),               # so the server finds the repo-root .env
    env=os.environ.copy(),
)

with MCPServerAdapter(server_params) as mcp_tools:
    analyst = Agent(role="Equity Research Analyst", tools=mcp_tools, ...)
```

**The detail that makes this a real story:** the crew runs in `venv-crewai`; the
MCP server needs `venv` (httpx, yfinance, mcp). Because stdio MCP is a
*subprocess*, they don't have to share a dependency graph — I point `command` at
the other venv's interpreter. **Process isolation as dependency isolation.** The
`with` block owns the subprocess lifecycle and tears it down.

> That's also the honest argument for MCP over in-process tools: the tool provider
> and the agent can have conflicting dependencies, different languages, and
> separate release cycles.

---

## AHP — the layer above

**Files:** [learn_ahp/](../../learn_ahp/) — pure stdlib simulation, no deps, no network.

The one diagram to draw on a whiteboard:

```
   IDE / Web / CLI clients          ← AHP: synchronized session state, multi-client
        │
   Agent Host / Session Server      ← runs the agent loop (Plan→Act→Observe)
        │
   tools, data, context             ← MCP: what learn_mcp/ provides
```

| | MCP | AHP |
|---|---|---|
| Connects | agent ↔ tools | session server ↔ client UIs |
| Shape | request → response | subscribe → state stream |
| Facing | model-facing | UI-facing |
| Clients | one | **many, concurrent** |
| Adds | tool integration | **synchronized, reconciled state** |

**What the simulation actually demonstrates** ([learn_ahp/demo.py](../../learn_ahp/demo.py)):
two clients post to one chat channel *optimistically*, so their views briefly
**disagree**; the server serializes both into one canonical `seq` order and
broadcasts; each client folds the authoritative stream over its `confirmed` state
and drops its own `pending` action — Bob's local ordering gets **reordered** to
match the server; all parties converge; a late joiner subscribes and gets full
state instantly.

**The mechanism to name:** *optimistic apply + write-ahead reconciliation*, with
`view() = confirmed + pending` and a **pure reducer run on both server and
client** ([ahp_core.py](../../learn_ahp/ahp_core.py)). Same reducer both sides is
what guarantees convergence — it's the CRDT-adjacent / Git-rebase intuition, and
the same idea behind optimistic UI in Redux or Figma's multiplayer.

**Follow-up: "Why would I need AHP if I have MCP?"**
> They're different axes. MCP gives the agent hands. AHP lets several UIs watch and
> steer *the same* agent session with consistent state — your IDE and your phone
> both attached to one run, both seeing the same tool calls, either able to answer
> an approval prompt. MCP has no concept of a second observer. A real AHP host
> would run MCP servers underneath and relay them to its clients.

> Caveat to state plainly: this is my own simulation for intuition, not the real
> SDK, and AHP is pre-1.0 and moving. I built it to understand the mechanics.

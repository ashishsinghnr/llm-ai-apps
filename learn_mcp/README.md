# 📈 Stock Analysis MCP Server (`learn_mcp`)

An **advanced, teaching-grade [Model Context Protocol](https://modelcontextprotocol.io)
server** for financial stock analysis and prediction. It's built to exercise **all three
MCP primitives** in one coherent, real-world domain:

| Primitive     | What it is                                   | Examples here                                             |
|---------------|----------------------------------------------|-----------------------------------------------------------|
| **Tools**     | Actions the model can invoke                 | `get_quote`, `compute_indicators`, `predict_price`, `analyze_stock` |
| **Resources** | Read-only, URI-addressed data                | `watchlist://current`, `stock://AAPL/snapshot`, `config://providers` |
| **Prompts**   | Reusable workflow templates                  | `analyze_ticker`, `compare_tickers`, `portfolio_review`   |

> ⚠️ **Educational only. Not financial advice.** The forecasts are transparent statistical
> models (they extrapolate past prices) and deliberately ignore news, earnings, and macro shocks.

---

## Architecture

```
learn_mcp/
├── server.py       # FastMCP wiring — registers Tools, Resources, Prompts (stdio entry)
├── data.py         # provider-abstracted data layer: async Finnhub + yfinance fallback + TTL cache
├── indicators.py   # pure-function technical indicators (SMA/EMA/RSI/MACD/Bollinger)
├── prediction.py   # transparent forecasters: linear trend + Monte Carlo GBM
├── storage.py      # watchlist JSON persistence (state behind the watchlist resource)
├── config.py       # env loading + Settings
└── tests/          # unit tests for the pure math (no network)
```

**Two design decisions worth understanding:**

1. **Provider fallback.** Finnhub's *free* tier does **not** serve historical stock candles,
   but technical indicators and prediction both need a price series. So `data.py` uses
   **Finnhub** for quotes / profile / fundamentals / news and falls back to **yfinance**
   (free, no key) for historical OHLCV. Controlled by `HISTORICAL_PROVIDER`
   (`auto` | `finnhub` | `yfinance`).
2. **Async hygiene.** Finnhub calls are async (`httpx`); yfinance is blocking, so it runs in
   a worker thread via `anyio.to_thread` — it never stalls the event loop.

---

## Setup

From the repo root (uses the existing `venv`):

```bash
venv/bin/pip install -r learn_mcp/requirements-mcp.txt
```

Add your Finnhub key to the repo-root `.env` (free key: https://finnhub.io/register):

```dotenv
FINNHUB_API_KEY=your-key-here
HISTORICAL_PROVIDER=auto        # falls back to yfinance for history
MCP_CACHE_TTL_SECONDS=60
```

> Without a Finnhub key, quotes/fundamentals/news return a clear error, **but** historical
> data, technical indicators, and prediction still work via the yfinance fallback.

---

## Verify

```bash
# 1. Unit tests (pure math, no network)
venv/bin/python -m pytest learn_mcp/tests -q

# 2. Smoke-test the server end-to-end with the bundled MCP client script
venv/bin/python -m learn_mcp.smoketest        # (see below)

# 3. Run the server directly over stdio (Ctrl-C to stop)
venv/bin/python -m learn_mcp.server
```

You can also inspect it visually with the MCP Inspector:

```bash
venv/bin/python -m mcp dev learn_mcp/server.py
```

---

## Wire it into a client

### Claude Desktop / Claude Code (`mcp.json` / config)

```json
{
  "mcpServers": {
    "stock-analysis": {
      "command": "/Users/ashishsingh/Documents/CodeWorkSpace/llmapps/venv/bin/python",
      "args": ["-m", "learn_mcp.server"],
      "cwd": "/Users/ashishsingh/Documents/CodeWorkSpace/llmapps"
    }
  }
}
```

Add to Claude Code with the CLI instead:

```bash
claude mcp add stock-analysis \
  -- /Users/ashishsingh/Documents/CodeWorkSpace/llmapps/venv/bin/python -m learn_mcp.server
```

(`cwd` matters — it lets the server find the repo-root `.env`.)

---

## Tools

| Tool | Description |
|------|-------------|
| `get_quote(symbol)` | Latest price, change %, day range, previous close |
| `get_company_profile(symbol)` | Name, exchange, industry, market cap |
| `get_fundamentals(symbol)` | P/E, EPS, P/B, beta, 52-week range, margins, ROE |
| `get_historical(symbol, days=180)` | Daily closes + which source was used |
| `compute_indicators(symbol, days=180)` | SMA/EMA/RSI/MACD/Bollinger + interpretation + signal |
| `predict_price(symbol, horizon_days=5, method="gbm")` | Forecast (`gbm` or `linear`) with band + prob-up |
| `analyze_stock(symbol)` | Composite technicals + fundamentals → BUY/HOLD/SELL |
| `compare_stocks(symbols)` | Side-by-side table across tickers |
| `get_company_news(symbol, days=7)` | Recent headlines |
| `manage_watchlist(action, symbol)` | `add` / `remove` / `list` / `clear` |

## Resources

| URI | Description |
|-----|-------------|
| `watchlist://current` | The persisted watchlist |
| `stock://{symbol}/snapshot` | Quote + headline fundamentals |
| `stock://{symbol}/profile` | Company profile |
| `market://status` | Is the US market open? |
| `config://providers` | Active providers + cache settings |

## Prompts

| Prompt | Arguments | Description |
|--------|-----------|-------------|
| `analyze_ticker` | `symbol` | Full guided single-stock analysis |
| `compare_tickers` | `symbols` (comma-separated) | Head-to-head comparison + ranking |
| `portfolio_review` | — | Reviews everything on the watchlist |
| `explain_prediction` | `symbol`, `horizon_days` | Narrates a forecast in plain language |

---

## Troubleshooting

**`SSL: self signed certificate in certificate chain`** — you're behind a corporate proxy
that intercepts TLS (common on VPNs). yfinance's `curl_cffi` client rejects it because its
bundled CA list lacks the proxy's root. **One-time fix (macOS):**

```bash
venv/bin/python -m learn_mcp.certs      # builds learn_mcp/data/ca-bundle.pem from
                                        # certifi + your macOS keychain roots
```

`config.py` auto-applies that bundle (`CURL_CA_BUNDLE`/`SSL_CERT_FILE`) on every start, so
the server just works afterwards. Re-run it if the corporate cert rotates. On non-macOS,
export `CURL_CA_BUNDLE=/path/to/corp-ca.pem` yourself. Never disable verification in code.

**Tools return `{"error": "FINNHUB_API_KEY is not set"}`** — expected for quote / profile /
fundamentals / news without a key. Historical, indicators, and prediction still work via the
yfinance fallback.

## The prediction models (plain English)

- **`linear`** — fits a straight line to *log*-prices and projects it forward. The band is the
  spread of the historical fit residuals. Deterministic, simple, trend-following.
- **`gbm`** — Geometric Brownian Motion Monte Carlo. Estimates daily drift (μ) and volatility
  (σ) from log-returns, simulates thousands of random price paths, and reports the mean plus
  the 5th–95th percentile band and the probability of finishing higher.

Both are **explainable and dependency-light** (numpy only). Every result includes an
`assumptions` block spelling out exactly what the model does and does not know.
```

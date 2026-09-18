# LLM Apps — Agent Framework Learning Tracks

A hands-on curriculum for building LLM applications. The same 13 agent patterns
are re-expressed across three frameworks so you can compare them
pattern-for-pattern, plus two standalone packages covering the Model Context
Protocol and multi-criteria decision-making.

Every sample runs against the **NERD_COMPLETION** proxy (OpenAI + Google
Gemini) and is instrumented for **Langfuse** and **New Relic AI Monitoring**.

## Where to start

| Track | Contents | Venv |
| ----- | -------- | ---- |
| [`1_langchain/`](1_langchain/) | **Start here.** 13 patterns × 2 providers — LangChain + LangGraph | `venv` |
| [`2_crewai/`](2_crewai/) | Role-based crews, MCP tool use, cost-aware routing | `venv-crewai` |
| [`3_pydantic_ai/`](3_pydantic_ai/) | The same 13 patterns, type-safe, both providers inline | `venv-pai` |
| [`4_llamaindex/`](4_llamaindex/) | Ingestion & retrieval in depth — real files, chunking strategy, persistence | `venv` |
| [`learn_mcp/`](learn_mcp/) | A real MCP server: stock quotes, indicators, forecasts | `venv` |
| [`learn_ahp/`](learn_ahp/) | Analytic Hierarchy Process over an agent message bus | `venv` |

The numbered tracks are **script curricula** — `cd` into one and run the samples
in order. `learn_mcp/` and `learn_ahp/` are **importable packages** run as
`python -m learn_mcp.server` from the repo root, which is why they keep
non-numeric names (Python module names cannot begin with a digit).

Setup instructions for each venv: [`setup/README.md`](setup/README.md).
Architecture, blog posts, and design specs: [`guides/`](guides/).

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r setup/requirements.txt

cp .env.example .env      # add NERD_COMPLETION_API_TOKEN + NERD_COMPLETION_BASE_URL

cd 1_langchain && python 01_basic_llm.py
```

## The 13 patterns

Each numbered sample has a `_google.py` twin (e.g. `04_agent_tools_google.py`)
that runs the identical pattern on Gemini.

### Foundations

| # | File | What you learn |
|---|------|----------------|
| 01 | `01_basic_llm.py` | Chat models, prompt templates, basic invocation |
| 02 | `02_chains_lcel.py` | LCEL pipe syntax, output parsers, sequential chains |
| 03 | `03_memory_chat.py` | Conversation history, session management, multi-turn chat |

### Agents & tools

| # | File | What you learn |
|---|------|----------------|
| 04 | `04_agent_tools.py` | `@tool` decorator, `create_agent()`, ReAct loop, AST-safe math |
| 05 | `05_multi_agent.py` | Specialized agents (research + writer), supervisor pattern |
| 06 | `06_streaming.py` | Token-by-token streaming, `astream_events` |

### LangGraph patterns

| # | File | Pattern | What you learn |
|---|------|---------|----------------|
| 07 | `07_langgraph.py` | Routing | `StateGraph`, conditional edges, LLM-driven routing |
| 08 | `08_rag.py` | RAG | Embeddings, retrieval, context-grounded generation |
| 09 | `09_structured_output.py` | Structured output | Pydantic models, `with_structured_output()` |
| 10 | `10_agentic_rag.py` | Agentic RAG | Agent-driven retrieval — search only when needed |
| 11 | `11_human_in_the_loop.py` | Human-in-the-loop | `interrupt()` / `Command(resume=...)`, checkpointer |
| 12 | `12_orchestrator_worker.py` | Orchestrator-worker | `Send()` API, dynamic parallelism, reducers |
| 13 | `13_evaluator_optimizer.py` | Evaluator-optimizer | Graph cycles, self-correcting feedback loop |

### Pattern diagrams

**07 — Routing**
```
START ──▶ classify ──┬──▶ handle_technical ──▶ END
                     ├──▶ handle_billing   ──▶ END
                     └──▶ handle_general   ──▶ END
```

**10 — Agentic RAG**
```
User Query ──▶ Agent decides ──┬──▶ [search_docs tool] ──▶ Agent reads ──▶ Answer
                               └──▶ Answer directly (no retrieval)
```

**11 — Human-in-the-Loop**
```
START ──▶ classify ──▶ check_action ──┬──▶ execute_action ──▶ END
                                      └──▶ human_review (interrupt) ──▶ execute_action ──▶ END
```

**12 — Orchestrator-Worker**
```
                                  ┌─────────────┐
                             ┌───▶│  worker (1)  │───┐
┌──────────────┐             │    └─────────────┘    │    ┌──────────────┐
│ orchestrator │── Send() ──┤    ┌─────────────┐    ├───▶│  synthesizer │──▶ END
│ (plan)       │             ├───▶│  worker (2)  │───┤    │ (combine)    │
└──────────────┘             │    └─────────────┘    │    └──────────────┘
                             └───▶│  worker (N)  │───┘
                                  └─────────────┘
```

**13 — Evaluator-Optimizer**
```
┌─────────────┐     ┌─────────────┐
│  generator   │────▶│  evaluator   │───▶ END  (if accepted)
│  (write)     │◀────│  (grade)     │
└─────────────┘     └─────────────┘
      ▲ feedback          │
      └───────────────────┘  (if rejected, loop back)
```

## Project structure

```
├── 1_langchain/               # LangChain + LangGraph track
│   ├── config.py              #   LLM clients, embeddings, retry + Langfuse helpers
│   ├── 01_basic_llm.py … 13_evaluator_optimizer.py  (+ _google twins)
│   ├── studio_graphs.py       #   graph exports for LangGraph Studio
│   └── langgraph.json         #   LangGraph Studio config
├── 2_crewai/                  # CrewAI track (own config.py + tests/)
├── 3_pydantic_ai/             # Pydantic AI track (own config.py)
├── 4_llamaindex/              # ingestion + retrieval deep dive (shares venv)
├── learn_mcp/                 # MCP server package (+ tests/)
├── learn_ahp/                 # AHP decision package
├── guides/                    # architecture, blog posts, design specs
├── setup/                     # requirements files, one per venv
├── newrelic.ini               # New Relic agent config (gitignored)
├── .env                       # API tokens (gitignored)
└── .env.example               # template for required env vars
```

Each track carries its own `config.py`, so `from config import ...` resolves
when you run samples from inside the track folder. The three configs are
genuinely different — they wrap different SDKs — not copies to keep in sync.

## Key design decisions

- **Per-track config** — LLM setup, retry logic, and Langfuse callbacks live in each track's `config.py`; sample files stay focused on teaching the pattern
- **Lazy error loading** — retry helpers import OpenAI/Google error classes on demand, so you don't need both SDKs installed
- **Optional observability** — `langfuse_config()` returns the base config unchanged when keys are missing, so samples run with or without credentials
- **AST-safe eval** — calculator tools use `ast.parse` + a whitelist instead of raw `eval()`
- **Structured tool observations** — tools return `Status`/`Summary`/`Next` fields, following the agent-harness-construction pattern
- **Dual-provider** — every pattern works on both OpenAI and Gemini via the NERD_COMPLETION proxy
- **Separate venvs** — CrewAI, PydanticAI, and LangChain pin conflicting dependencies; see [`setup/README.md`](setup/README.md)

## Observability

Two independent backends — pick either, or run both:

| Backend      | What it captures                                     | Strength                                              |
| ------------ | ---------------------------------------------------- | ----------------------------------------------------- |
| Langfuse     | Per-trace LLM/tool/retriever spans, tokens, sessions | Purpose-built LLM tracing, prompt mgmt, dataset evals |
| New Relic AI | LLM events inside full APM/transaction traces        | Co-located with infra metrics, alerting, SLOs         |

### Langfuse

Wired via the LangChain `CallbackHandler` integration ([docs](https://langfuse.com/integrations/frameworks/langchain)). The callback attaches at every invocation in `config={"callbacks": [...]}`, so:

- Model, tokens, and cost are auto-captured
- Spans nest correctly across LCEL chains, agents, and LangGraph nodes
- Samples 03 (memory) and 11 (HITL) set a `session_id`, so multi-turn flows group in the Sessions view
- Each sample tags traces (`sample-NN`, pattern name, `openai`/`google`) for filtering

**Setup:**

1. Get keys from the Langfuse UI → **Settings → API Keys**
2. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` in `.env` (see `.env.example`)
3. Run any sample — traces post asynchronously and flush in the script's `finally` block
4. View at your `LANGFUSE_BASE_URL` → **Tracing → Traces / Sessions**

Without those keys the helpers are no-ops; samples still run.

#### Troubleshooting — `SSLCertVerificationError` on corporate networks

Repeated `SSLCertVerificationError: self-signed certificate in certificate chain` means a TLS-inspecting proxy (Zscaler, Netskope) is in the path. Python's `requests` uses [certifi](https://pypi.org/project/certifi/)'s trust store and never sees your corporate root CA, even though the macOS keychain does:

```bash
pip install pip-system-certs          # patches requests to use the OS trust store
# or:
export REQUESTS_CA_BUNDLE=/path/to/corp-ca.pem
```

### New Relic AI Monitoring

Every track reports to New Relic, by one of two routes:

| Track | Route |
| ----- | ----- |
| [`1_langchain/`](1_langchain/) | the `newrelic` Python agent (`newrelic-admin run-program`), which instruments LangChain natively |
| [`3_pydantic_ai/`](3_pydantic_ai/), [`4_llamaindex/`](4_llamaindex/) | OTLP export — New Relic ingests OpenTelemetry spans directly, no agent needed |

The OTLP route exists because the `newrelic` agent has no Pydantic AI or
LlamaIndex instrumentation: it would report transaction traces with no LLM or
retrieval detail inside them. Those tracks emit OpenTelemetry spans and ship the
same spans to Langfuse and New Relic in parallel. Note the OTLP ingest host
differs from the agent collector host — see
[`4_llamaindex/README.md`](4_llamaindex/README.md#observability).

Auto-captures LLM calls (model, tokens, duration, cost), chain executions, agent/tool invocations, prompt/response content, and distributed traces.

1. Set `NEW_RELIC_LICENSE_KEY` in `.env`
2. Confirm in `newrelic.ini`:
   ```ini
   ai_monitoring.enabled = true
   ai_monitoring.streaming.enabled = true
   ai_monitoring.record_content.enabled = true
   ```
3. Run from inside a track — `newrelic.ini` stays at the repo root, so reference it one level up:
   ```bash
   cd 1_langchain
   NEW_RELIC_CONFIG_FILE=../newrelic.ini newrelic-admin run-program python 01_basic_llm.py
   ```
4. View in **New Relic UI → AI Monitoring**

## LangGraph Studio

```bash
cd 1_langchain
langgraph dev
# Open: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

Graphs: Agent Tools, Router, Agentic RAG, Human-in-the-Loop, Orchestrator-Worker, Evaluator-Optimizer.

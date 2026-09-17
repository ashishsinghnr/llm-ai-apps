# 01 — One-Page Cheatsheet

Read this in the 5 minutes before the call.

## Core definitions (say these exactly)

| Term | Definition that survives follow-up |
|---|---|
| **Chain** | Fixed pipeline. Control flow decided by *you*, at author time. |
| **Agent** | LLM decides which tool to call and when to stop. Control flow decided by the *model*, at run time. |
| **ReAct** | Reason → Act → Observe → repeat. The loop that makes an agent an agent. |
| **Tool** | A function whose *docstring and type hints are the prompt*. The LLM reads the schema, not the body. |
| **RAG** | Retrieve relevant text, put it in the prompt, generate grounded on it. Always retrieves. |
| **Agentic RAG** | Retrieval is a *tool*. The agent decides whether to search at all. |
| **State machine (LangGraph)** | Nodes transform state; edges route. Enables cycles, checkpoints, resume. |
| **Checkpointer** | Persists graph state per `thread_id`. Required for `interrupt()`/resume. |
| **Reducer** | How concurrent writes to one state key merge. `Annotated[list, operator.add]` = append. |
| **MCP** | Protocol for agent↔tools. Request/response, model-facing. Tools + Resources + Prompts. |
| **AHP** | Protocol for session-server↔client-UIs. Subscribe/state-stream, multi-client, reconciled. |

## Decision rules (the questions they actually ask)

**Chain or agent?**
> If I can draw the flowchart, it's a chain. Agents cost more tokens and latency
> and are nondeterministic — only pay that when the path genuinely depends on
> input. My sample 07 uses an LLM to *classify*, then plain conditional edges to
> route. Cheaper and more debuggable than letting an agent decide.

**RAG or agentic RAG?**
> Basic RAG retrieves for "what is 2+2?" too — wasted latency and tokens, plus
> irrelevant context that can *degrade* the answer. Agentic RAG makes retrieval
> a tool. The trade: one extra LLM round-trip to make the decision. Worth it
> when a meaningful share of traffic doesn't need retrieval.

**Which framework?**
> LangGraph when the control flow is the hard part (cycles, HITL, checkpoints).
> CrewAI when the work maps to human roles and sequential handoff. Pydantic AI
> when type safety and testability matter most and the flow is mostly linear.

**LangGraph or plain Python?**
> Use the graph when you need at least one of: cycles, durable checkpoints,
> resume-after-interrupt, or dynamic fan-out. Otherwise `if`/`while` is clearer.
> My Pydantic AI track proves this — 11 of 13 patterns needed no graph library;
> only orchestrator-worker (12) and evaluator-optimizer (13) did.

## Numbers to quote

| Metric | Value | Source |
|---|---|---|
| Cost saving from model routing + cache | measured per-run, printed | `crewai_samples/06_cost_aware_crew.py` |
| Cheap vs strong model price gap | gpt-5-mini ≈ 5× cheaper than gpt-5 | gateway `/models` |
| Cached input token billed at | ~10% of full price | `CACHE_DISCOUNT = 0.10` |
| Loop economics break-even | below ~50% accept rate, a loop costs more than it saves | `07_market_digest.py` |
| Max iterations on eval loop | 3 | `13_evaluator_optimizer.py:145` |
| RAG chunking | 300 chars, 50 overlap, k=3 | `08_rag.py:79-86` |

## The 8 patterns in one line each

1. **Prompt→LLM** — one call, templated. (`01`)
2. **Chain/LCEL** — `prompt \| llm \| parser`, fixed order. (`02`)
3. **Memory** — replay history each turn; LLMs are stateless. (`03`)
4. **Agent+Tools** — ReAct loop over `@tool` functions. (`04`)
5. **Routing** — classify once, dispatch to a specialist. (`07`)
6. **RAG / Agentic RAG** — grounded generation; retrieval always vs on demand. (`08`, `10`)
7. **Human-in-the-loop** — `interrupt()` before irreversible actions. (`11`)
8. **Orchestrator-worker & Evaluator-optimizer** — dynamic parallel fan-out; self-correcting cycle. (`12`, `13`)

## Three things that make you sound senior

1. **"The verifier must be cheaper and stricter than the generator, and it must
   not be the generator."** Sample 07's gate is pure Python — an LLM grading its
   own output correlates its errors with its mistakes.

2. **"Tool output is prompt real estate."** Every tool in this repo returns
   `Status:` / `Summary:` / `Next:` — so a failure tells the model what to do
   next instead of just failing. `04_agent_tools.py:66-72`.

3. **"Retry only what's transient."** Retrying a 401 or a validation error just
   burns money. `config.py:108-127` builds the retryable-exception tuple lazily
   and narrowly: rate limits, connection errors, 5xx. Nothing else.

## Landmines — what NOT to say

| Don't say | Say instead |
|---|---|
| "Agents are better than chains" | "Agents buy flexibility with tokens, latency, and nondeterminism" |
| "RAG fixes hallucination" | "RAG *reduces* it by grounding; it can still misread retrieved context" |
| "I used LangChain memory" | "I replay message history per turn — `RunnableWithMessageHistory` keyed by session" |
| "We use GPT-5 for everything" | "Route by task difficulty — tool-calling is cheap-model work; synthesis isn't" |
| "It works" | "Here's the trace, the token count, and the cost per run" |

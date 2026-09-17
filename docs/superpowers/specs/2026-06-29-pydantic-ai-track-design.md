# Pydantic AI Sample Track — Design

**Date:** 2026-06-29
**Status:** Approved (backbone + Route-A recommendation); implementation in progress.

## Goal

Add a parallel **Pydantic AI** learning track that mirrors the existing 13 LangChain/LangGraph
samples (01–13), so learners can compare the two frameworks pattern-for-pattern. Same NERD proxy,
same teaching progression, expressed the Pydantic AI way.

## Decisions (locked)

| Decision | Choice |
|---|---|
| **Scope** | Mirror all 13 patterns. |
| **Provider layout** | One file per sample; each script runs the pattern through **both** OpenAI and Google inline and prints both outputs. 13 files total. |
| **Observability** | All three: **Logfire** (native), **Langfuse** (via Logfire→OTel), **New Relic** (BackgroundTask + openai-SDK auto-instrumentation). Each backend independently enabled by key presence; no-op safe when missing. |
| **Graph patterns** | Agent-native by default. Showcase `pydantic-graph` (GraphBuilder) for **12 (orchestrator-worker)** and **13 (evaluator-optimizer)** — the two that are genuinely graph-shaped (parallel fan-out/fan-in; cycle). |
| **Gemini routing** | **Route A** (preferred): both providers through `OpenAIChatModel` + `OpenAIProvider(base_url=NERD_BASE_URL)`, differ only by model name. **Route B** fallback: `GoogleModel` + `GoogleProvider(http_client=...)` mirroring current `config.py`. Phase-0 spike decides. |

## Versions / environment

- Python 3.11.7 (existing `venv/`).
- `pydantic-ai` **2.0.0** (full package — bundles providers + Logfire SDK). `pydantic-graph` 2.0.0 (locked with it).
- Models via proxy: `gpt-5` (OpenAI), `gemini-2.5-flash` (Google) — same as the LangChain track.

### Key Pydantic AI 2.0 API facts (verified against v2.0.0 source)

- OpenAI-compatible proxy: `OpenAIChatModel("name", provider=OpenAIProvider(base_url=..., api_key=...))`.
- `GoogleProvider` has **no `base_url`** — only `api_key` / `http_client` (drives Route A preference).
- Output: `output_type=` (not `result_type`); read `result.output` (not `.data`); `@agent.output_validator`.
- Tools: `@agent.tool` (takes `RunContext`), `@agent.tool_plain` (no ctx); raise `ModelRetry` to retry.
- Deps: `Agent(deps_type=...)`, `@agent.instructions` / `@agent.system_prompt` dynamic decorators, `ctx.deps`.
- Memory: pass `message_history=result.all_messages()`.
- Streaming: `async with agent.run_stream(...) as r: async for t in r.stream_text(delta=True)`.
- Multi-agent: call a sub-agent inside a tool, pass `usage=ctx.usage`; `UsageLimits` / `RunUsage` from `pydantic_ai.usage`.
- `pydantic-graph` 2.0: `GraphBuilder`, `BaseNode`, `@g.step`, `g.node()`, `g.edge_from(g.start_node).to(...)`, `g.build()`, `await graph.run(inputs=...)`. **Async-only, no `run_sync`, no built-in persistence.**
- Observability: `logfire.configure()`, `logfire.instrument_pydantic_ai()`, `logfire.instrument_openai()`; export to other OTel backends via `send_to_logfire=False` + OTLP, or `additional_span_processors`.

## Architecture

```
pydantic_ai_samples/
├── config.py                 # model factories, run-both-providers helper, observability, retry
├── 01_basic_llm.py … 13_evaluator_optimizer.py
└── README.md                 # run instructions + what differs from the LangChain track
```

- Directory is `pydantic_ai_samples` (NOT `pydantic_ai`, which would shadow the installed package).
- Run from repo root: `python pydantic_ai_samples/01_basic_llm.py` (script dir lands on `sys.path`,
  so `from config import ...` resolves to the sibling and `from pydantic_ai import Agent` resolves to the package).

### `config.py` responsibilities

- `get_openai_model()` → `OpenAIChatModel("gpt-5", provider=OpenAIProvider(base_url, api_key))`.
- `get_google_model()` → Route A by default (Gemini via the OpenAI-compatible endpoint); Route B fallback retained.
- `PROVIDERS` registry + `run_both_providers(build_and_run)` helper so each sample's "run on both" loop is written once.
- `setup_observability()` / `flush_observability()` — configure Logfire + OTel fan-out to Langfuse + New Relic once per process; idempotent; no-op safe per backend.
- `with_retry(...)` — thin transient-error wrapper for parity with the LangChain track (most retry handled by Pydantic AI's own `retries=` / `ModelRetry`).

## 13-Sample mapping

| # | Pattern | Pydantic AI expression | pydantic-graph? |
|---|---|---|---|
| 01 | Basic LLM + prompt templates | `Agent(model, instructions=...)`, `run_sync`; static + dynamic (`@agent.instructions`) prompts | no |
| 02 | Chains / LCEL | Compose agents in Python: output of one feeds the next; structured intermediate | no |
| 03 | Memory / multi-turn chat | `message_history=result.all_messages()` across turns; session id surfaced to traces | no |
| 04 | Agent + tools | `@agent.tool_plain` calculator (AST-safe), time, word-analyzer; automatic ReAct loop | no |
| 05 | Multi-agent (supervisor) | Delegation: coordinator agent whose tools call researcher + writer sub-agents; `usage=ctx.usage` | no |
| 06 | Streaming | `run_stream` + `stream_text(delta=True)`; also `run_stream_events` for typed events | no |
| 07 | Routing | Classifier agent w/ enum `output_type` → Python dispatch to handler agents | no (agent-native) |
| 08 | RAG | Embeddings via openai SDK on proxy (`text-embedding-3-small`) + in-memory cosine store + context injection | no |
| 09 | Structured output | `output_type=BaseModel`, `@agent.output_validator`, retries | no |
| 10 | Agentic RAG | Agent with a `search_docs` tool it calls only when needed | no |
| 11 | Human-in-the-loop | Approval-gated tool loop: agent proposes action → console confirm → resume. (no checkpointer in graph 2.0) | no (agent-native) |
| 12 | Orchestrator-worker | **GraphBuilder**: orchestrator node plans → parallel worker nodes (`asyncio`)→ synthesizer node | **yes** |
| 13 | Evaluator-optimizer | **GraphBuilder**: generator ↔ evaluator cycle with structured verdict + feedback until accepted/max-iters | **yes** |

## Build phases

0. **Spike** — install `pydantic-ai`; prove OpenAI + Gemini both return a completion through the proxy; pick Route A or B.
1. **Foundation** — `config.py`, `requirements.txt`, `.env.example` updates.
2. **Samples 01–06** — basics, tools, multi-agent, streaming.
3. **Samples 07–13** — routing, RAG, structured, agentic RAG, HITL, orchestrator-worker, evaluator-optimizer.
4. **Docs** — `pydantic_ai_samples/README.md`; update root README to reference the new track.
5. **Verify** — run samples through the proxy; confirm both-provider output.

## Risks

- **Gemini-via-OpenAI-endpoint** may be rejected by the proxy → Route B fallback (kept ready).
- **New, 6-day-old `pydantic-graph` 2.0** API for 12/13 → keep those two graphs small; agent-native fallback exists if blocked.
- **Triple observability** complexity → each backend independent + no-op safe; never breaks a sample run.

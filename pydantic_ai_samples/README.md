# Pydantic AI Sample Track

A parallel re-expression of the repo's 13 LangChain/LangGraph samples using
**[Pydantic AI](https://pydantic.dev/docs/ai/) 2.0** — so you can compare the
two frameworks pattern-for-pattern. Every sample runs the same example against
**both OpenAI and Google Gemini** (through the same NERD proxy) and prints both,
side by side, in one run.

## Why a separate venv?

Pydantic AI 2.0 pulls in `google-genai>=2.0`, which **conflicts** with the
LangChain track's `langchain-google-genai` (needs `google-genai<2.0`). So this
track installs into its own virtual environment, leaving the LangChain track
untouched.

```bash
# From the repo root
python3 -m venv venv-pai
source venv-pai/bin/activate
pip install -r requirements-pai.txt
```

Reuses the same `.env` as the rest of the repo (`NERD_COMPLETION_*`,
`LANGFUSE_*`, `NEW_RELIC_LICENSE_KEY`). See the root `.env.example` for the
optional Pydantic-AI-only variables (`LOGFIRE_TOKEN`, `NEW_RELIC_OTLP_ENDPOINT`,
`PAI_OPENAI_MODEL`, `PAI_GOOGLE_MODEL`).

## Run

```bash
# From the repo root, with venv-pai active:
python pydantic_ai_samples/01_basic_llm.py
python pydantic_ai_samples/12_orchestrator_worker.py
# ...etc
```

Each script: configures observability once → runs the pattern on OpenAI → runs
it again on Google → flushes traces.

## Samples

| #  | File | Pattern | Pydantic AI building blocks |
|----|------|---------|------------------------------|
| 01 | `01_basic_llm.py` | Basic agent + prompts | `Agent`, static vs `@agent.instructions` (deps-driven) |
| 02 | `02_chains.py` | Composition ("chains") | Sequential agents, typed `output_type` hand-off |
| 03 | `03_memory_chat.py` | Memory / multi-turn | `message_history=result.all_messages()` |
| 04 | `04_agent_tools.py` | Agent + tools | `@agent.tool_plain`, automatic ReAct loop |
| 05 | `05_multi_agent.py` | Multi-agent | Agent delegation via tools, `usage=ctx.usage` |
| 06 | `06_streaming.py` | Streaming | `agent.run_stream()` + `stream_text(delta=True)` |
| 07 | `07_routing.py` | Routing | Classifier `output_type=Literal[...]` + Python dispatch |
| 08 | `08_rag.py` | RAG | Proxy embeddings + cosine retrieval + context injection |
| 09 | `09_structured_output.py` | Structured output | `output_type=BaseModel`, `@agent.output_validator`, `ModelRetry` |
| 10 | `10_agentic_rag.py` | Agentic RAG | A `search_docs` tool the agent calls only when needed |
| 11 | `11_human_in_the_loop.py` | Human-in-the-loop | Structured classify + approval-gated control flow |
| 12 | `12_orchestrator_worker.py` | Orchestrator-worker | **pydantic-graph**: plan → parallel workers → synthesize |
| 13 | `13_evaluator_optimizer.py` | Evaluator-optimizer | **pydantic-graph**: generate ↔ evaluate cycle |

## How this track differs from the LangChain track

- **Model-agnostic by design.** One `Agent` swaps providers by changing the
  model — so instead of two files per sample (`xx.py` + `xx_google.py`), each
  sample is a single file that runs **both** providers inline.
- **Provider wiring (`config.py`).**
  - **OpenAI** uses the proxy's OpenAI-compatible endpoint directly
    (`OpenAIChatModel` + `OpenAIProvider(base_url=...)`).
  - **Gemini** uses the Google-native path (`GoogleModel` + a `genai.Client`
    with `api_version="v1"`), because the proxy does *not* bridge Gemini onto
    the OpenAI schema. A small custom httpx transport strips the
    `functionCall.id` field that the proxy's `v1` endpoint rejects, so
    tool-calling works on Gemini too.
- **Graph patterns are mostly agent-native.** Routing (07), HITL (11),
  orchestration, and eval loops express naturally with plain agents +
  `asyncio`/`while`/dispatch. Only **12** and **13** use `pydantic-graph`
  (Pydantic AI's LangGraph analog), because those are genuinely graph-shaped
  (parallel fan-out/fan-in; a cycle).
- **No checkpointer for HITL.** `pydantic-graph` 2.0 has no built-in
  persistence, so sample 11 implements the approval gate with explicit control
  flow rather than `interrupt()`/`Command(resume=...)`. For real apps you'd
  block on a UI/Slack/ticket at that point, or step through a graph with
  `graph.iter()`.

## Observability

Pydantic AI emits **OpenTelemetry** spans via **Logfire**. `config.py` configures
this once and fans the spans out to every backend whose keys are present
(each is independent and best-effort — a missing key just disables that one):

- **Logfire** (Pydantic's own UI) — enabled when `LOGFIRE_TOKEN` is set.
- **Langfuse** — OTLP/HTTP export to `…/api/public/otel/v1/traces` (Basic auth).
- **New Relic** — OTLP/HTTP export to its **OTLP ingest host** (`api-key` header).
  Note this is *not* `NEW_RELIC_HOST` (that's the APM-agent collector, which does
  not accept OTLP). `config.py` auto-derives the OTLP host from `NEW_RELIC_HOST`:
  `staging-collector.*` → `staging-otlp.nr-data.net`, EU → `otlp.eu01.nr-data.net`,
  else US prod `otlp.nr-data.net`. Override with `NEW_RELIC_OTLP_ENDPOINT`.

> **Verify it's actually landing.** Live runs silence per-batch OTLP errors to
> keep output clean, so a misconfigured backend can fail invisibly. Run a real
> connectivity probe any time:
> ```python
> import sys; sys.path.insert(0, "pydantic_ai_samples")
> from config import check_observability; check_observability()
> # [check] Langfuse   …  ->  ✓ OK
> # [check] New Relic  …  ->  ✓ OK
> ```

> Behind a corporate TLS-inspecting proxy you may see SSL errors on export.
> `requirements-pai.txt` includes `pip-system-certs` (same fix the root README
> documents) so the OTLP exporter trusts the OS certificate store. Export
> failures never interrupt a sample.

## Notes

- Provider model defaults: `gpt-5` and `gemini-2.5-flash` (override with
  `PAI_OPENAI_MODEL` / `PAI_GOOGLE_MODEL`).
- Embeddings (samples 08, 10) always use OpenAI (`text-embedding-3-small`) via
  the proxy, independent of which provider generates the answer.

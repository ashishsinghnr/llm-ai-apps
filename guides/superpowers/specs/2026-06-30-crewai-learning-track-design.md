# CrewAI Learning Track + Support-Triage Capstone — Design

**Date:** 2026-06-30
**Status:** Approved (design); ready for implementation planning.

## Goal

Add a self-contained **CrewAI** learning track alongside the existing LangChain/LangGraph (`01`–`13`)
and Pydantic AI tracks. Two parts: (1) a progression of small, single-concept **numbered examples**
that teach each CrewAI primitive, and (2) a **capstone** — a support-triage assistant — that combines
the primitives the way a real CrewAI application does. Everything runs through the same NERD_COMPLETION
proxy used by the rest of the repo.

CrewAI is grounded against the **v1.15.1** docs (verified, not from memory — see API facts below), because
CrewAI's API changed substantially between 0.x and 1.x.

## Decisions (locked)

| Decision | Choice |
|---|---|
| **Shape** | Progressive numbered examples (learn each piece) **then** a capstone (combine them). |
| **Providers** | Single, switchable via config. Default `gpt-5` through the proxy; one-line Gemini switch. No per-example provider twins (CrewAI makes provider a single model-string change, so twins add files without learning value). |
| **Observability** | **None for now.** Pure CrewAI; rely on `verbose=True` console narration. (Can add Langfuse/New Relic later.) |
| **Capstone domain** | **Support-triage assistant** — knowledge/RAG + routing + human-in-the-loop. |
| **Project/CLI coverage** | Pure-Python for all examples + capstone, **plus one** project-style demo showing the `crewai create` JSONC-first and classic-YAML scaffolds and `crewai run`. |
| **Isolation** | Dedicated `venv-crewai` + root `requirements-crewai.txt` (CrewAI's litellm/chromadb/lancedb deps conflict with the pinned `langchain==1.2.x` stack). Reuses existing `.env`. |

## Non-goals (YAGNI)

- No OpenAI+Google twin files (single switchable config instead).
- No external observability stack in the examples.
- No live web-search tools (would need extra API keys); the capstone uses a **local** knowledge base.
- No production deployment (`crewai deploy`, CrewAI AMP) — mentioned in README, not built.

## Versions / environment

- Python **3.11.7** (CrewAI requires `>=3.10,<3.14` ✓). Dedicated `venv-crewai`.
- `crewai` + `crewai-tools`, pinned to a 1.15.x-compatible set (resolve exact pins in Phase 0).
- Models via proxy: `gpt-5` (OpenAI-compatible path), optional `gemini-2.5-flash`. Embeddings: `text-embedding-3-small` (proxy already serves it — proven by root `config.get_embeddings()`).

### Key CrewAI v1.15.1 API facts (verified against the v1.15.1 docs)

- **LLM via proxy:** `from crewai import LLM` → `LLM(model="openai/gpt-5", base_url=NERD_BASE_URL, api_key=NERD_API_TOKEN, temperature=...)`. The kwarg is **`base_url`** (NOT `api_base`); the model **must** carry a provider prefix (`openai/…`); `api_key` is required even for keyless endpoints. LiteLLM is the engine under the hood.
- **Agent:** `Agent(role, goal, backstory, llm, tools=[], allow_delegation=False, reasoning=False, max_iter=20, verbose=...)`. `allow_code_execution`/`code_execution_mode` are **deprecated** in 1.x.
- **Task:** `Task(description, expected_output, agent, context=[...], output_pydantic=Model, output_json=Model, guardrail=fn_or_str, guardrails=[...], guardrail_max_retries=3, markdown=, output_file=)`. `max_retries` is **deprecated** → use `guardrail_max_retries`. Guardrail fn signature: `(TaskOutput) -> tuple[bool, Any]`; a string guardrail builds an LLM validator automatically.
- **Crew:** `Crew(agents=[...], tasks=[...], process=Process.sequential|hierarchical, memory=, planning=, manager_llm=, manager_agent=, embedder=, verbose=)`. `kickoff(inputs=)` / `kickoff_for_each([...])` / `akickoff()` (native async) / `kickoff_async()` (thread). Returns **CrewOutput** (`.raw`, `.pydantic`, `.json_dict`, `.tasks_output`, `.token_usage`).
- **Process:** only `sequential` and `hierarchical` exist (no `consensual`). Hierarchical needs `manager_llm` **or** a custom `manager_agent`.
- **Delegation:** `allow_delegation=True` auto-adds "Delegate work to coworker" / "Ask question to coworker" tools.
- **Tools:** pre-built from `crewai_tools` (e.g. `SerperDevTool`, `FileReadTool`); custom from `crewai.tools` — `@tool("Name")` decorator (docstring = description) **or** `BaseTool` subclass with `name`/`description`/`args_schema: Type[BaseModel]` + `_run(self, ...)`. Tools are passed as **instances**.
- **Flow:** `from crewai.flow.flow import Flow, listen, start, router, or_, and_`. Subclass `Flow[StateModel]` (Pydantic, recommended) or `Flow` (dict). `@start()` entry points; `@listen(method)` chaining (receives upstream return value); `@router(method)` returns a string label that downstream `@listen("label")` branch on; `or_()`/`and_()` for multi-source. State at `self.state.x` (typed) or `self.state["x"]` (dict); auto `id`. `flow.kickoff()`, `flow.plot("name")`. `@persist` for SQLite state persistence. Embed a crew with `MyCrew().crew().kickoff(inputs=...)` inside a step.
- **Human-in-the-loop:** `from crewai.flow.human_feedback import human_feedback` (requires CrewAI ≥1.8.0) — decorator stacked on a flow method with `message=`, `emit=[outcomes]`, `llm=`, `default_outcome=`; matching `@listen("outcome")` fires; result is a `HumanFeedbackResult`. (Task-level `human_input=True` is the simpler alternative.)
- **Memory:** `Crew(memory=True)` → unified `Memory` (replaces old short/long/entity split), backed by **LanceDB** under `./.crewai/memory` (or `$CREWAI_STORAGE_DIR`). Default embedder = OpenAI `text-embedding-3-large` → must be routed via `embedder=` for our proxy.
- **Knowledge (RAG):** sources from `crewai.knowledge.source.*` (`StringKnowledgeSource`, `PDFKnowledgeSource`, `CSVKnowledgeSource`, `TextFileKnowledgeSource`, …); attach via `knowledge_sources=[...]` at Crew or Agent level. Files must live in a `./knowledge/` dir relative to cwd. Stored in **ChromaDB**. Default embedder = OpenAI `text-embedding-3-small` → route via `embedder=`.
- **CLI:** `uv tool install crewai`; `crewai create crew|flow <name>` (crew defaults to JSONC-first; `--classic` = YAML + `@CrewBase`); `crewai install`; `crewai run` (runs both crews and flows); `crewai flow plot`; `crewai train|test|replay|reset-memories`. `crewai flow kickoff` is deprecated.

## Architecture

```
llmapps/
├── requirements-crewai.txt              # NEW — root-level; venv-crewai instructions in header
└── crewai_samples/
    ├── config.py                        # get_crew_llm(), get_crew_embedder(); reuses .env
    ├── README.md                        # setup, concept map, run instructions, LangChain↔CrewAI table
    ├── 01_basic_crew.py
    ├── 02_multi_agent_crew.py
    ├── 03_custom_tools.py
    ├── 04_structured_output.py
    ├── 05_hierarchical_process.py
    ├── 06_flows.py
    ├── 07_flows_with_crews.py
    ├── 08_knowledge_and_memory.py
    ├── 09_project_style_demo/
    │   ├── README.md                    # annotated walkthrough: crewai create / crewai run
    │   ├── jsonc_crew/                  # representative `crewai create crew` output (JSONC-first)
    │   └── classic_crew/                # representative `--classic` output (YAML + @CrewBase)
    └── capstone_support_triage/
        ├── main.py                      # SupportTriageFlow (the orchestrator)
        ├── crews/
        │   ├── classifier_crew.py       # categorize + confidence (Pydantic output)
        │   └── resolver_crew.py         # draft answer using knowledge/RAG + guardrail
        ├── knowledge/                   # local support KB docs (markdown)
        ├── sample_tickets.py            # demo tickets to run through the flow
        └── README.md
```

- Directory is `crewai_samples` (not `crewai`, which would shadow the installed package — same rule the Pydantic AI track follows).
- Run from repo root, e.g. `python crewai_samples/01_basic_crew.py`; the script dir lands on `sys.path` so `from config import get_crew_llm` resolves to the sibling helper.
- Examples needing knowledge/memory run from their own directory (CrewAI resolves `./knowledge` and `./.crewai` relative to cwd).

### `crewai_samples/config.py` responsibilities

- `get_crew_llm(model="gpt-5", temperature=0.7) -> LLM` — `LLM(model=f"openai/{model}", base_url=NERD_BASE_URL, api_key=NERD_API_TOKEN, temperature=temperature)`. Docstring documents the one-line Gemini switch (`model="gemini/..."` or the proxy `openai/`-prefixed Gemini name).
- `get_crew_embedder() -> dict` — embedder config dict pointing memory/knowledge at the proxy's `text-embedding-3-small`. Exact key names confirmed in Phase 0 (see risks); local `sentence-transformer` fallback documented.
- Reuses the existing root `.env` (`NERD_COMPLETION_API_TOKEN`, `NERD_COMPLETION_BASE_URL`).

## Example mapping (8 numbered, one concept each)

| # | File | Teaches | Key API |
|---|---|---|---|
| 01 | `basic_crew` | One agent, one task, sequential crew; reading output; proxy LLM wiring | `Agent`, `Task`, `Crew.kickoff()`, `CrewOutput.raw` |
| 02 | `multi_agent_crew` | Multiple agents, sequential process, task-to-task context | `context=[...]`, `tasks_output` |
| 03 | `custom_tools` | Giving agents capabilities, two ways | `@tool` decorator + `BaseTool`/`args_schema`/`_run` (safe-AST calculator) |
| 04 | `structured_output` | Typed results + validation/retry | `output_pydantic`, function + LLM-string `guardrail`, `result.pydantic` |
| 05 | `hierarchical_process` | Manager-led delegation (orchestrator-worker analog) | `Process.hierarchical`, `manager_llm`, `allow_delegation` |
| 06 | `flows` | Deterministic, stateful orchestration | `Flow[State]`, `@start`/`@listen`/`@router`, `or_`/`and_`, `flow.plot()` |
| 07 | `flows_with_crews` | Embedding a Crew inside a Flow step (bridge to capstone) | `MyCrew().crew().kickoff()` inside `@listen` |
| 08 | `knowledge_and_memory` | Built-in RAG + persistent memory, both via proxy embedder | `knowledge_sources=[...]`, `memory=True`, `embedder=` |

### Project-style demo (`09_project_style_demo/`)

Committed, annotated representations of both CLI scaffolds — **JSONC-first** (`crew.jsonc` + `agents/*.jsonc`) and **classic** (`--classic`: `config/agents.yaml`, `config/tasks.yaml`, `@CrewBase` + `@agent`/`@task`/`@crew`) — with a README walking through `crewai install` / `crewai run`. Purpose: understand the production project layout without scattering the capstone across config files.

## Capstone — `SupportTriageFlow`

A Flow orchestrating multiple Crews:

```
@start ingest_ticket
   → classify        (Classifier Crew → Pydantic: {category, confidence, reason})
   → @router on confidence:
        high → resolve   (Resolver Crew uses local knowledge/RAG; guardrail-checked answer)
        low  → @human_feedback (approve / edit / escalate)  → resolve or escalate
   → finalize        (write resolution to output; memory=True remembers recurring issues)
```

Structured Flow state (Pydantic): `ticket`, `category`, `confidence`, `draft_response`, `needs_human`, `resolution`. Combines: Flow + structured state + router + multiple Crews + knowledge/RAG + guardrails + human-in-the-loop + memory + proxy LLM/embedder. Self-contained: ships fake support KB docs + a few sample tickets; runs with only the proxy creds.

## Build phases

0. **Spike** — create `venv-crewai`; install `crewai`/`crewai-tools`; prove `gpt-5` returns a completion through the proxy via `LLM(...)`; **confirm the embedder→proxy config keys** (or settle the sentence-transformer fallback). Pin versions.
1. **Foundation** — `requirements-crewai.txt`, `crewai_samples/config.py`, `.env.example`/README setup notes.
2. **Examples 01–05** — basic crew, multi-agent, tools, structured output + guardrails, hierarchical.
3. **Examples 06–08** — flows, flows-with-crews, knowledge + memory.
4. **Project-style demo** — generate + annotate the JSONC and classic scaffolds.
5. **Capstone** — `SupportTriageFlow`, classifier + resolver crews, knowledge base, sample tickets.
6. **Docs** — `crewai_samples/README.md`; update root README to reference the new track.
7. **Verify** — run examples through the proxy; confirm capstone end-to-end on sample tickets.

## Risks

- **Embedder-through-proxy (examples 08 + capstone):** CrewAI's embedder-config key names for a custom base URL need confirming in Phase 0. The proxy is proven to serve `text-embedding-3-small` via the OpenAI SDK, so this is likely fine; fallback is a local `sentence-transformer` embedder (no API), at the cost of a heavier dep.
- **Dependency conflicts:** CrewAI's deps clash with the pinned `langchain==1.2.x` stack → mitigated by the dedicated `venv-crewai` + separate requirements file.
- **LiteLLM request shape vs. proxy:** LiteLLM's OpenAI-compatible headers differ slightly from `langchain_openai`. Low risk (both hit the same endpoint), confirmed in the Phase-0 spike.
- **Human-in-the-loop in a non-interactive run:** `@human_feedback`/`human_input` block on stdin. The capstone will support a non-interactive/auto-approve mode for scripted demo runs.

# .NET Agent Config Gap-Detector — Design

**Date:** 2026-07-23
**Status:** Approved (design); ready for implementation planning.

## Goal

Add one new LangGraph learning sample, `14_data_gap_agent.py` (+ `_google.py` twin), that teaches a
**tool-calling agent that audits observability configuration**. The scenario: a New Relic .NET APM
agent has been reporting into an account; our LangGraph agent inspects its reported settings, compares
them against a best-practice checklist, and produces a structured report of what instrumentation is
missing or misconfigured. This is a learning sample — like `01`–`13` — not a production tool run against
a real account by default.

## Motivating idea (from brainstorm)

The user wants a "Data Agent" that continuously watches what a New Relic language agent (e.g. .NET) is
reporting and flags gaps on the fly. Scoped down for a single learning sample:
- **Gap type:** missing instrumentation/configuration (not live telemetry-stream anomaly detection —
  that is a distinct, larger problem involving timeseries gap detection and is out of scope here).
- **Continuity:** this sample runs once and exits, like every other numbered sample in this repo. It
  is not a polling/cron loop. The docstring notes that real continuous monitoring would wrap this
  script in a scheduler — that wrapper is not built.

## Decisions (locked)

| Decision | Choice |
|---|---|
| **Track** | LangGraph numbered series (`14_data_gap_agent.py`), following `01`–`13` conventions exactly. |
| **Pattern** | Tool-calling ReAct-style agent (per sample 04) + structured final output (per sample 09). |
| **Data source** | Dual: live NerdGraph query if `NEW_RELIC_USER_API_KEY` + `NEW_RELIC_ACCOUNT_ID` are set; otherwise a bundled JSON fixture. The LLM doesn't choose between them — the tool itself resolves this deterministically and reports which path it used. |
| **Checklist** | Hardcoded dict of ~5-8 common .NET agent best-practice settings, returned by a second tool. Not fetched from any external source. |
| **Continuity** | One-shot run only. No in-script polling loop. |
| **Providers** | Both OpenAI and Google variants, matching every other numbered sample. |
| **Observability** | Same as all existing samples: wrapped in `newrelic.agent.BackgroundTask`, traced via `langfuse_config`/`flush_langfuse`. |

## Non-goals (YAGNI)

- No live telemetry timeseries/anomaly gap detection (data-gap-in-pipeline scenario) — explicitly deferred.
- No real scheduling/cron/daemon wrapper for continuous execution.
- No support for agent languages other than .NET (Java, Node, etc. checklists are not built).
- No write-back to New Relic (e.g. auto-remediating config) — read-only, report-only.
- No new test suite — consistent with the rest of the numbered samples, verified by direct execution.

## Architecture

```
llmapps/
├── 14_data_gap_agent.py            # NEW — OpenAI variant
├── 14_data_gap_agent_google.py     # NEW — Google Gemini variant
├── sample_data/
│   └── dotnet_agent_config.json    # NEW — fixture: realistic but incomplete .NET agent config snapshot
└── .env.example                    # UPDATED — + NEW_RELIC_USER_API_KEY, NEW_RELIC_ACCOUNT_ID (optional)
```

### Graph shape

```
START ──▶ agent (tool-calling LLM) ──▶ tools? ──yes──▶ tools ──▶ agent
                                          │
                                          no
                                          ▼
                                  structured_output ──▶ END
```

Standard ReAct tool-loop (agent ⇄ tools via conditional edge, same shape as sample 04), followed by one
extra structured-output call once the loop ends, converting the accumulated tool findings into a
typed `GapReport`.

### State

```python
class AgentState(TypedDict):
    entity_name: str
    messages: Annotated[list, add_messages]
    report: GapReport | None
```

### Tools

- `get_dotnet_agent_config(entity_name: str) -> dict`
  - If `NEW_RELIC_USER_API_KEY` and `NEW_RELIC_ACCOUNT_ID` are both set: POST a NerdGraph query
    (`https://api.newrelic.com/graphql`) for the named APM entity's reported agent settings.
  - On missing credentials, request failure, or empty result: fall back to loading
    `sample_data/dotnet_agent_config.json`.
  - Always prints which path was used (`live_nerdgraph` or `sample_fixture`) so example runs are
    transparent about data provenance.
- `get_dotnet_best_practices() -> dict`
  - Returns a hardcoded checklist covering: distributed tracing enabled, custom instrumentation
    points defined, error collector configured, transaction tracer explain-plan threshold set,
    log forwarding / log-context injection enabled, high security mode awareness.

### Output schema

```python
class GapItem(BaseModel):
    setting: str
    currently: str
    expected: str
    why_it_matters: str

class GapReport(BaseModel):
    entity_name: str
    gaps: list[GapItem]
    source: Literal["live_nerdgraph", "sample_fixture"]
```

### Error handling

- The NerdGraph tool catches request/connection exceptions internally and falls back to the fixture
  rather than raising — a data-fetch failure should degrade gracefully, not crash the graph, matching
  how the rest of the sample is meant to run without any account credentials.
- LLM calls go through `invoke_with_retry` / `run_with_retry` from `config.py`, matching every other
  sample's retry convention.

### Examples section

Two runs, mirroring the "multiple scenarios" convention of samples like 13:
1. Default run with no NerdGraph credentials present — deterministic fixture-backed gap report.
2. A run that explicitly documents (via a printed note) what would change if `NEW_RELIC_USER_API_KEY`
   / `NEW_RELIC_ACCOUNT_ID` were set — without requiring the user to have a real account to run the
   sample end-to-end.

### Boilerplate (unchanged conventions)

- `newrelic.agent.register_application(timeout=30)` + `BackgroundTask(..., group="LangChain")`.
- `langfuse_config(tags=["sample-14", "data-gap-agent", "openai"])` (`"google"` tag for the twin).
- `flush_langfuse()` + `newrelic.agent.shutdown_agent(timeout=10)` in `finally`.
- Docstring header in the same style as `13_evaluator_optimizer.py`: pattern summary, key concepts,
  ASCII pipeline diagram, "why this matters", scenario description, run command.

## Testing

Consistent with the rest of the repo: no automated test suite for numbered samples. Verified by
running the script directly and confirming:
- Fixture path produces a non-empty, sensible `GapReport` with `source == "sample_fixture"`.
- If real credentials are supplied locally (manual, out of scope for CI), the live path is exercised
  and `source == "live_nerdgraph"`.

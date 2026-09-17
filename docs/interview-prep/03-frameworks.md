# 03 — Framework Comparison (Your Differentiator)

Most candidates know one framework. You built the same 13 patterns in three.
This section is how you turn that into a hiring signal.

---

## The same pattern, three ways

### Agent + tools

```python
# LangChain — decorator on a module-level function, agent assembled after
@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    ...
agent = create_agent(llm, tools=[calculate], system_prompt="...")
```

```python
# Pydantic AI — tools attach to the agent; type hints are the schema
agent = Agent(model, instructions="...")

@agent.tool_plain
def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    ...
result = agent.run_sync(question).output      # .output is typed
```

```python
# CrewAI — tools attach to a role-playing agent
analyst = Agent(role="Equity Data Gatherer", goal="...", backstory="...",
                llm=llm, tools=mcp_tools)
task = Task(description="...", expected_output="...", agent=analyst)
Crew(agents=[analyst], tasks=[task], process=Process.sequential).kickoff()
```

**What the difference tells you:** CrewAI makes you write `role`/`goal`/
`backstory` — persona *is* the API, because prompt-as-persona is its whole thesis.
Pydantic AI makes `output_type` first-class and gives you a typed `.output`.
LangChain is the most unopinionated and therefore the most verbose.

### Human-in-the-loop — the sharpest contrast

```python
# LangGraph — real pause/resume across processes
decision = interrupt({...})                       # graph halts, state persisted
app_graph.stream(Command(resume={"approved": True}), config)
```

```python
# Pydantic AI — no checkpointer in pydantic-graph 2.0, so: explicit control flow
if sensitive and not human_approval(plan.action, query, decision):
    print("  Result: request DENIED — no action taken.")
    continue
```

**This is the best framework-evaluation answer you have:**

> LangGraph's `interrupt()` isn't sugar for an `if` — it's durable suspension.
> State is checkpointed under a `thread_id`, so approval can arrive in a different
> process, after a deploy, hours later. pydantic-graph 2.0 has no built-in
> persistence, so I implemented the same *safety* pattern with an explicit gate,
> and documented the difference honestly in the track README rather than pretending
> parity. If a product needed approvals surviving a restart, that difference alone
> would pick LangGraph.

### Orchestrator-worker

```python
# LangGraph — Send() + reducer
def assign_workers(state) -> list[Send]:
    return [Send("worker", {...}) for s in state["sections"]]
completed_sections: Annotated[list[str], operator.add]
```

```python
# Pydantic AI — pydantic-graph nodes as dataclasses
@dataclass
class Plan(BaseNode[State, Deps, str]):
    async def run(self, ctx: GraphRunContext[State, Deps]) -> Work: ...

@dataclass
class Work(BaseNode[State, Deps, str]):
    async def run(self, ctx) -> Synthesize: ...     # asyncio.gather inside
```

Note the typing: `BaseNode[State, Deps, str]` and a `run` whose **return type
annotation declares the edge**. The graph shape is type-checked at author time —
mistype the next node and your type checker catches it. LangGraph's edges are
runtime strings.

---

## Comparison table (memorize the shape, not the words)

| Dimension | LangChain/LangGraph | CrewAI | Pydantic AI |
|---|---|---|---|
| Core abstraction | `Runnable`, `StateGraph` | `Agent`/`Task`/`Crew` | `Agent` + `output_type` |
| Mental model | State machine | Role-playing team | Typed function call |
| Control flow | Explicit nodes/edges | Process (sequential/hierarchical) | Plain Python + optional graph |
| Cycles | Native | Retries via guardrail | pydantic-graph |
| Durable HITL | ✅ checkpointer + `interrupt()` | ❌ | ❌ (2.0) |
| Type safety | Weak (TypedDict, string edges) | Weak | **Strong** (generics, validators) |
| Structured output | `with_structured_output()` | `output_pydantic=` + `guardrail=` | `output_type=` + `@output_validator` |
| Observability | Callbacks (Langfuse handler) | Callbacks / token_usage | **OpenTelemetry native** (Logfire) |
| Provider swap | Two files per sample | `llm=` per agent | One file, both providers |
| Ecosystem | Largest | Growing, MCP built-in | Smaller, newest |
| Best for | Complex stateful workflows | Role-decomposable work | Typed, testable pipelines |

## Verdict lines (deliver as opinion, with a reason)

- **LangGraph** — "When control flow *is* the problem: cycles, durable
  human gates, dynamic fan-out. The cost is verbosity and stringly-typed edges."
- **CrewAI** — "Fastest from zero to a working multi-agent demo, and MCP support
  is built in. The cost is opacity — it reports token usage at *crew* level, not
  per agent, which is why sample 06 splits into two single-agent crews to
  attribute cost honestly."
- **Pydantic AI** — "Best typing and OTel story; `output_type` plus
  `@output_validator` with `ModelRetry` gives validation-driven retries as a
  first-class thing. Youngest, so gaps like HITL persistence are real."

## The two war stories (specifics beat opinions)

**1. A dependency conflict forced an architectural decision.**
> Pydantic AI 2.0 requires `google-genai>=2.0`; the LangChain track's
> `langchain-google-genai` pins `<2.0`. Irreconcilable in one environment, so
> the Pydantic AI track gets its own venv (`requirements-pai.txt`) and shares the
> same `.env`. Isolate the environment, share the config — a monorepo-with-multiple-
> venvs pattern rather than forcing one dependency graph.

**2. The proxy didn't behave, and I fixed it at the transport layer.**
> The gateway's Gemini path needs `api_version="v1"` (the SDK defaults to `v1beta`
> → 404), and `ChatGoogleGenerativeAI`'s pydantic validator overwrites the
> `client` field on init — so I construct the `genai.Client` and assign
> `llm.client` *after* construction ([config.py:56-84](../../config.py#L56-L84)).
> On the Pydantic AI side the proxy's `v1` endpoint rejects `functionCall.id`, so
> that track ships a custom httpx transport that strips the field — otherwise
> tool-calling on Gemini fails outright. Both are documented at the call site,
> because a future reader would otherwise "clean up" the workaround.

That second story is worth telling: it shows you debug across SDK, proxy, and HTTP
layers rather than switching providers when something 404s.

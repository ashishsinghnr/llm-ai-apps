# CrewAI Learning Track + Support-Triage Capstone — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained CrewAI learning track — eight single-concept numbered examples, a project-style CLI demo, and a support-triage capstone (Flow + Crews) — all routed through the existing NERD_COMPLETION proxy.

**Architecture:** Pure-Python CrewAI in a new `crewai_samples/` subfolder (mirrors `pydantic_ai_samples/`), isolated in its own `venv-crewai`. A thin `config.py` builds a proxy-routed `LLM` and embedder. Examples teach one primitive each and build toward a capstone where a `Flow` orchestrates a classifier Crew and a knowledge-backed resolver Crew with routing, guardrails, human-in-the-loop, and memory.

**Tech Stack:** Python 3.11.7, `crewai` + `crewai-tools` (v1.15.x), LiteLLM (CrewAI's LLM engine), Pydantic, pytest (helpers only), the NERD_COMPLETION OpenAI-compatible proxy.

## Global Constraints

- **Python:** `>=3.10,<3.14` (3.11.7 present). Dedicated `venv-crewai` — never install CrewAI into the existing LangChain `venv/` (litellm/chromadb/lancedb conflict with pinned `langchain==1.2.x`).
- **LLM construction (verbatim pattern):** `LLM(model="openai/<name>", base_url=NERD_BASE_URL, api_key=NERD_API_TOKEN)`. Kwarg is **`base_url`** (never `api_base`); model **must** be prefixed `openai/`; `api_key` always required.
- **Temperature (Task-1 spike finding):** the default proxy model `gpt-5` accepts **only its default temperature (1)** — sending any explicit `temperature` returns HTTP 400. So `get_crew_llm` must NOT forward `temperature` for gpt-5, and examples must not rely on a custom temperature with gpt-5.
- **Tracing noise:** suppress CrewAI's informational tracing prompt by setting `CREWAI_TRACING_ENABLED=false` (done once in `config.py` via `os.environ.setdefault`).
- **Provider:** single, switchable via `config.get_crew_llm(model=...)`. Default `gpt-5`. No OpenAI/Google twin files.
- **Observability:** none. Use `verbose=True` console output only.
- **Secrets:** read from the existing repo-root `.env` (`NERD_COMPLETION_API_TOKEN`, `NERD_COMPLETION_BASE_URL`). Never hard-code keys.
- **Directory name:** `crewai_samples` (NOT `crewai`, which would shadow the installed package).
- **Run location:** examples run from repo root as `python crewai_samples/NN_*.py`; knowledge/memory examples and the capstone run from their own directory (CrewAI resolves `./knowledge` and `./.crewai` relative to cwd).
- **Embeddings (Task-1 spike finding):** route memory/knowledge through the proxy via `config.get_crew_embedder()`. The embedder config dict uses **`api_base`** (NOT `base_url` — `base_url` silently bypasses the proxy → 401). Proxy embeddings confirmed working; `sentence-transformer` fallback documented but not needed.
- **No external API keys** beyond the proxy (no Serper/web-search tools).
- **CrewAI v1.15.1 deprecations to avoid:** Agent `allow_code_execution`/`code_execution_mode`; Task `max_retries` (use `guardrail_max_retries`). Process has only `sequential`/`hierarchical`.

---

## File Structure

| Path | Responsibility |
|---|---|
| `requirements-crewai.txt` | Root-level pinned deps + `venv-crewai` setup header |
| `crewai_samples/config.py` | `get_crew_llm()`, `get_crew_embedder()`; loads `.env` |
| `crewai_samples/tools.py` | Shared deterministic tool helpers (safe-eval) reused by examples + tests |
| `crewai_samples/01_basic_crew.py` … `08_knowledge_and_memory.py` | One concept each |
| `crewai_samples/09_project_style_demo/` | Annotated JSONC + classic-YAML scaffolds + walkthrough README |
| `crewai_samples/capstone_support_triage/main.py` | `SupportTriageFlow` orchestrator |
| `crewai_samples/capstone_support_triage/crews/classifier_crew.py` | `ClassifierCrew` → Pydantic `Classification` |
| `crewai_samples/capstone_support_triage/crews/resolver_crew.py` | `ResolverCrew` → knowledge-backed answer + guardrail |
| `crewai_samples/capstone_support_triage/triage_logic.py` | Pure helpers: `decide_route()`, `request_human_decision()` (unit-tested) |
| `crewai_samples/capstone_support_triage/knowledge/` | Local support KB docs |
| `crewai_samples/capstone_support_triage/sample_tickets.py` | Demo tickets |
| `crewai_samples/tests/` | pytest unit tests for pure helpers only |
| `crewai_samples/README.md` | Setup, concept map, LangChain↔CrewAI table, run instructions |
| `README.md` (root) | Add a pointer to the CrewAI track |

---

## Task 1: Environment spike + dependency pins

De-risks the two unknowns before any examples are written: (a) does `gpt-5` complete through the proxy via CrewAI's `LLM`, and (b) what embedder config routes embeddings through the proxy.

**Files:**
- Create: `requirements-crewai.txt`
- Create: `crewai_samples/SPIKE_NOTES.md` (findings; deleted or folded into README at Task 16)

**Interfaces:**
- Produces: confirmed pin set in `requirements-crewai.txt`; confirmed embedder dict shape consumed by Task 2's `get_crew_embedder()`.

- [ ] **Step 1: Create the venv and install CrewAI**

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
python3 -m venv venv-crewai
source venv-crewai/bin/activate
pip install --upgrade pip
pip install crewai crewai-tools pytest
```

- [ ] **Step 2: Record the resolved versions into `requirements-crewai.txt`**

Run `pip show crewai crewai-tools | grep -E '^(Name|Version)'` and write the file with the actual resolved versions:

```
# CrewAI sample track — dependencies
# ===================================
# Install into a DEDICATED venv (keep it separate from the LangChain track:
# CrewAI pulls litellm/chromadb/lancedb, which conflict with langchain==1.2.x).
#
#   python3 -m venv venv-crewai
#   source venv-crewai/bin/activate
#   pip install -r requirements-crewai.txt
#
# Reuses the repo-root .env (NERD_COMPLETION_API_TOKEN, NERD_COMPLETION_BASE_URL).

crewai==<resolved>
crewai-tools==<resolved>
python-dotenv==1.2.1
pytest==<resolved>
```

- [ ] **Step 3: Spike the proxy chat completion**

Create a throwaway `crewai_samples/_spike.py` and run it from repo root with the venv active:

```python
import os
from dotenv import load_dotenv
load_dotenv()
from crewai import LLM

llm = LLM(
    model="openai/gpt-5",
    base_url=os.environ["NERD_COMPLETION_BASE_URL"],
    api_key=os.environ["NERD_COMPLETION_API_TOKEN"],
    temperature=0,
)
print("CHAT:", llm.call("Reply with exactly: PROXY_OK"))
```

Run: `python crewai_samples/_spike.py`
Expected: prints a response containing `PROXY_OK`. If it fails with an auth/base_url error, fix the env wiring before proceeding.

- [ ] **Step 4: Spike the embedder through the proxy**

Append to `_spike.py` and re-run:

```python
from crewai import Agent, Task, Crew, Process
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource

embedder = {
    "provider": "openai",
    "config": {
        "model": "text-embedding-3-small",
        "api_key": os.environ["NERD_COMPLETION_API_TOKEN"],
        "base_url": os.environ["NERD_COMPLETION_BASE_URL"],
    },
}
src = StringKnowledgeSource(content="The capital of Atlantis is Poseidonis.")
a = Agent(role="QA", goal="Answer from knowledge", backstory="You answer only from provided knowledge.", llm=llm, verbose=True)
t = Task(description="What is the capital of Atlantis?", expected_output="One word.", agent=a)
crew = Crew(agents=[a], tasks=[t], process=Process.sequential, knowledge_sources=[src], embedder=embedder, verbose=True)
print("KNOW:", crew.kickoff().raw)
```

Run: `python crewai_samples/_spike.py`
Expected: answer mentions `Poseidonis` and no OpenAI-auth error (proves embeddings went through the proxy).

- [ ] **Step 5: Record findings and the embedder decision**

Write `crewai_samples/SPIKE_NOTES.md` capturing: resolved versions; that the `base_url`/`config` embedder shape works (or, if it failed, the `sentence-transformer` fallback below). Fallback embedder if Step 4 fails:

```python
# fallback: local embeddings, no proxy/network (heavier dep, install sentence-transformers)
embedder = {"provider": "sentence-transformer", "config": {"model": "all-MiniLM-L6-v2"}}
```

- [ ] **Step 6: Clean up and commit**

```bash
rm crewai_samples/_spike.py
git add requirements-crewai.txt crewai_samples/SPIKE_NOTES.md
git commit -m "chore: pin CrewAI deps and record proxy/embedder spike findings"
```

---

## Task 2: Shared config + safe-eval tool helper

**Files:**
- Create: `crewai_samples/config.py`
- Create: `crewai_samples/tools.py`
- Create: `crewai_samples/tests/test_config.py`, `crewai_samples/tests/test_tools.py`
- Create: `crewai_samples/tests/__init__.py` (empty)

**Interfaces:**
- Produces:
  - `get_crew_llm(model: str = "gpt-5", temperature: float = 0.7) -> crewai.LLM`
  - `get_crew_embedder() -> dict`
  - `NERD_API_TOKEN: str | None`, `NERD_BASE_URL: str | None`
  - `safe_eval(expression: str) -> str` (raises `ValueError` on disallowed input)

- [ ] **Step 1: Write `config.py`**

```python
"""CrewAI sample track — shared configuration (NERD_COMPLETION proxy).

CrewAI routes LLM calls through LiteLLM. For an OpenAI-compatible proxy the
model name MUST be prefixed `openai/`, the LLM kwarg is `base_url` (not
api_base), and api_key is required even if the proxy is keyless.

Switch model by changing the name; it is sent `openai/`-prefixed to the proxy:
    get_crew_llm("gpt-5")   # default — served by the proxy via CrewAI's native
                            # OpenAI path (verified in the Task-1 spike).
Non-OpenAI providers (e.g. "gemini/...") route through LiteLLM and require
`pip install litellm` plus proxy support; gpt-5 is the verified default and is
what every example in this track uses.

Task-1 spike findings baked in here:
  - gpt-5 only accepts its DEFAULT temperature (1); sending any explicit
    temperature → HTTP 400. So we forward `temperature` only for non-gpt-5
    models (kept in the signature for call-site symmetry + future models).
  - The embedder config dict uses `api_base` (NOT `base_url`; base_url
    bypasses the proxy → 401).
"""
import os
from dotenv import load_dotenv

load_dotenv()
# Suppress CrewAI's informational tracing prompt across all examples.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

NERD_API_TOKEN = os.environ.get("NERD_COMPLETION_API_TOKEN")
NERD_BASE_URL = os.environ.get("NERD_COMPLETION_BASE_URL")


def get_crew_llm(model: str = "gpt-5", temperature: float | None = None):
    """Return a CrewAI LLM bound to the NERD_COMPLETION proxy.

    `temperature` is forwarded only for models that accept it; gpt-5 (the
    default proxy model) rejects any explicit temperature, so it is omitted
    for gpt-5 regardless of the argument.
    """
    from crewai import LLM

    kwargs = {
        "model": f"openai/{model}",
        "base_url": NERD_BASE_URL,
        "api_key": NERD_API_TOKEN,
    }
    if temperature is not None and not model.startswith("gpt-5"):
        kwargs["temperature"] = temperature
    return LLM(**kwargs)


def get_crew_embedder() -> dict:
    """Embedder config for memory/knowledge, routed through the proxy.

    NOTE: the OpenAI embedder config key is `api_base` (NOT `base_url`);
    `base_url` silently bypasses the proxy and 401s. If the proxy ever stops
    serving embeddings, swap to the local fallback:
        {"provider": "sentence-transformer", "config": {"model": "all-MiniLM-L6-v2"}}
    """
    return {
        "provider": "openai",
        "config": {
            "model": "text-embedding-3-small",
            "api_key": NERD_API_TOKEN,
            "api_base": NERD_BASE_URL,
        },
    }
```

- [ ] **Step 2: Write the failing config test**

```python
# crewai_samples/tests/test_config.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import get_crew_llm, get_crew_embedder


def test_default_model_is_gpt5_via_proxy():
    # CrewAI 1.15.1 stores the suffix in .model and the prefix in .provider.
    llm = get_crew_llm()
    assert llm.model == "gpt-5"
    assert llm.provider == "openai"


def test_gpt5_temperature_is_not_forwarded():
    # gpt-5 rejects an explicit temperature; the guard must drop it (not pass 0.5).
    assert getattr(get_crew_llm(temperature=0.5), "temperature", None) != 0.5


def test_embedder_targets_proxy():
    cfg = get_crew_embedder()
    assert cfg["provider"] == "openai"
    assert cfg["config"]["model"] == "text-embedding-3-small"
    assert "api_base" in cfg["config"]  # api_base, not base_url (Task-1 spike)
```

- [ ] **Step 3: Run config test (expect PASS — config already written)**

Run: `cd crewai_samples && python -m pytest tests/test_config.py -v`
Expected: 3 passed.

- [ ] **Step 4: Write `tools.py` with the safe-eval helper**

```python
"""Deterministic tool helpers shared across CrewAI examples."""
import ast
import math

_SAFE_NAMES = {"sqrt": math.sqrt, "pow": pow, "abs": abs, "round": round}
_ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Call, ast.Name,
    ast.Load,  # Name nodes carry a Load context that ast.walk visits (py3.11)
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.USub, ast.UAdd,
)


def safe_eval(expression: str) -> str:
    """Evaluate a math expression via AST validation (no raw eval)."""
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed element: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _SAFE_NAMES:
            raise ValueError(f"Unknown function: {node.id}")
    code = compile(tree, "<calc>", "eval")
    return str(eval(code, {"__builtins__": {}}, _SAFE_NAMES))  # noqa: S307
```

- [ ] **Step 5: Write the tools test**

```python
# crewai_samples/tests/test_tools.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from tools import safe_eval


def test_safe_eval_arithmetic():
    assert safe_eval("1547 * 23 + 2") == "35583"


def test_safe_eval_allows_whitelisted_funcs():
    assert safe_eval("sqrt(144)") == "12.0"


def test_safe_eval_rejects_attacks():
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('echo hi')")
```

- [ ] **Step 6: Run tools test**

Run: `cd crewai_samples && python -m pytest tests/test_tools.py -v`
Expected: 3 passed.

- [ ] **Step 7: Commit**

```bash
git add crewai_samples/config.py crewai_samples/tools.py crewai_samples/tests/
git commit -m "feat: add CrewAI sample config + safe-eval tool with unit tests"
```

---

## Task 3: Example 01 — basic crew (the template)

**Files:**
- Create: `crewai_samples/01_basic_crew.py`

**Interfaces:**
- Consumes: `config.get_crew_llm`.
- Produces: the canonical file shape (module docstring → build agent/task/crew → `if __name__ == "__main__"` run) that Tasks 4–10 follow.

- [ ] **Step 1: Write the example**

```python
"""CrewAI Sample 01: Basic Crew
================================
The smallest CrewAI program: one Agent, one Task, one Crew.

Concepts:
  - Agent(role/goal/backstory) — role-play prompt that shapes behavior
  - Task(description/expected_output) — what to do + what "done" looks like
  - Crew(agents, tasks, process) — the team + how it runs
  - crew.kickoff(inputs=...) — run it; {placeholders} fill from inputs
  - CrewOutput.raw — the final text result

Run (from repo root, venv-crewai active):
  python crewai_samples/01_basic_crew.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process

llm = get_crew_llm(temperature=0.3)

explainer = Agent(
    role="Technical Explainer",
    goal="Explain technical topics simply and accurately",
    backstory="A seasoned educator who turns jargon into plain English.",
    llm=llm,
    verbose=True,
)

explain_task = Task(
    description="Explain what {topic} is, in 3 short paragraphs, for a beginner.",
    expected_output="Three concise, beginner-friendly paragraphs.",
    agent=explainer,
)

crew = Crew(
    agents=[explainer],
    tasks=[explain_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "vector embeddings"})
    print("\n=== RESULT ===\n")
    print(result.raw)
```

- [ ] **Step 2: Run through the proxy**

Run: `python crewai_samples/01_basic_crew.py`
Expected: `verbose` agent logs, then `=== RESULT ===` followed by 3 paragraphs about vector embeddings. Exit code 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/01_basic_crew.py
git commit -m "feat: CrewAI example 01 — basic crew"
```

---

## Task 4: Example 02 — multi-agent crew with task context

**Files:**
- Create: `crewai_samples/02_multi_agent_crew.py`

**Interfaces:**
- Consumes: `config.get_crew_llm`.

- [ ] **Step 1: Write the example**

```python
"""CrewAI Sample 02: Multi-Agent Crew
======================================
Two agents collaborating in a sequential process. The writer task receives the
researcher task's output via `context=[...]`.

Concepts:
  - Multiple agents in one crew
  - Task.context — feed an earlier task's output into a later task
  - CrewOutput.tasks_output — inspect each task's result

Run:
  python crewai_samples/02_multi_agent_crew.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process

llm = get_crew_llm(temperature=0.4)

researcher = Agent(
    role="Research Analyst",
    goal="Gather the key facts about {topic}",
    backstory="A meticulous analyst who collects accurate, relevant facts.",
    llm=llm, verbose=True,
)
writer = Agent(
    role="Content Writer",
    goal="Turn research notes into a tight summary",
    backstory="A clear writer who distills notes into prose.",
    llm=llm, verbose=True,
)

research_task = Task(
    description="List 5 key facts about {topic}.",
    expected_output="5 concise bullet points.",
    agent=researcher,
)
write_task = Task(
    description="Using the research, write a 1-paragraph summary of {topic}.",
    expected_output="One well-structured paragraph.",
    agent=writer,
    context=[research_task],
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "retrieval-augmented generation"})
    print("\n=== PER-TASK OUTPUTS ===")
    for i, t in enumerate(result.tasks_output, 1):
        print(f"\n--- Task {i} ---\n{t.raw}")
    print("\n=== FINAL ===\n", result.raw)
```

- [ ] **Step 2: Run through the proxy**

Run: `python crewai_samples/02_multi_agent_crew.py`
Expected: research bullets in Task 1 output, a paragraph in Task 2/FINAL. Exit 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/02_multi_agent_crew.py
git commit -m "feat: CrewAI example 02 — multi-agent crew with task context"
```

---

## Task 5: Example 03 — custom tools (`@tool` + `BaseTool`)

**Files:**
- Create: `crewai_samples/03_custom_tools.py`

**Interfaces:**
- Consumes: `config.get_crew_llm`, `tools.safe_eval`.

- [ ] **Step 1: Write the example**

```python
"""CrewAI Sample 03: Custom Tools
=================================
Two ways to give an agent a capability:
  (a) the @tool decorator (quick) — docstring becomes the tool description
  (b) a BaseTool subclass (structured) — explicit Pydantic args_schema + _run

Imports: pre-built tools come from `crewai_tools`; the primitives to BUILD
tools come from `crewai.tools`.

Run:
  python crewai_samples/03_custom_tools.py
"""
from typing import Type
from config import get_crew_llm
from tools import safe_eval
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool, BaseTool
from pydantic import BaseModel, Field

llm = get_crew_llm(temperature=0)


# (a) decorator style
@tool("Calculator")
def calculator(expression: str) -> str:
    """Evaluate a math expression like '2 ** 10' or 'sqrt(144)'."""
    try:
        return safe_eval(expression)
    except ValueError as e:
        return f"ERROR: {e}"


# (b) BaseTool style
class WordCountInput(BaseModel):
    text: str = Field(..., description="Text to analyze.")


class WordCounter(BaseTool):
    name: str = "Word Counter"
    description: str = "Count words and characters in a piece of text."
    args_schema: Type[BaseModel] = WordCountInput

    def _run(self, text: str) -> str:
        return f"words={len(text.split())} chars={len(text)}"


analyst = Agent(
    role="Quant Assistant",
    goal="Answer using the calculator and word counter tools",
    backstory="You always use tools for math and text stats; never guess.",
    llm=llm,
    tools=[calculator, WordCounter()],
    verbose=True,
)

task = Task(
    description=(
        "Compute 1547 * 23 + sqrt(625). Then count the words in this sentence: "
        "'CrewAI tools let agents act'."
    ),
    expected_output="The numeric result and the word/char counts.",
    agent=analyst,
)

crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential, verbose=True)

if __name__ == "__main__":
    print("\n=== RESULT ===\n", crew.kickoff().raw)
```

- [ ] **Step 2: Run through the proxy**

Run: `python crewai_samples/03_custom_tools.py`
Expected: verbose logs show tool calls; result includes `35606` (= 1547*23 + sqrt(625) = 35581 + 25) and `words=5`. Exit 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/03_custom_tools.py
git commit -m "feat: CrewAI example 03 — custom tools (@tool + BaseTool)"
```

---

## Task 6: Example 04 — structured output + guardrail

**Files:**
- Create: `crewai_samples/04_structured_output.py`
- Create: `crewai_samples/tests/test_guardrail.py`

**Interfaces:**
- Consumes: `config.get_crew_llm`.
- Produces: `summarize_guardrail(output) -> tuple[bool, object]` (importable for the unit test).

- [ ] **Step 1: Write the example with a Pydantic output and a function guardrail**

```python
"""CrewAI Sample 04: Structured Output + Guardrail
==================================================
  - output_pydantic=Model  -> result.pydantic is a typed object
  - guardrail=fn           -> validate/transform before the result is accepted;
                              on (False, msg) the agent retries (guardrail_max_retries)

Run:
  python crewai_samples/04_structured_output.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process, TaskOutput
from pydantic import BaseModel

llm = get_crew_llm(temperature=0.2)


class Summary(BaseModel):
    title: str
    bullets: list[str]


def summarize_guardrail(output: "TaskOutput"):
    """Require 3-5 bullets; otherwise ask the agent to redo it."""
    obj = output.pydantic
    if obj is None or not (3 <= len(obj.bullets) <= 5):
        return (False, "Provide between 3 and 5 bullets.")
    return (True, output)


summarizer = Agent(
    role="Summarizer",
    goal="Produce a structured summary of {topic}",
    backstory="You output clean, well-scoped structured summaries.",
    llm=llm, verbose=True,
)

task = Task(
    description="Summarize {topic} as a title and 3-5 bullet points.",
    expected_output="A title and 3-5 bullets.",
    agent=summarizer,
    output_pydantic=Summary,
    guardrail=summarize_guardrail,
    guardrail_max_retries=2,
)

crew = Crew(agents=[summarizer], tasks=[task], process=Process.sequential, verbose=True)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "the CrewAI framework"})
    s = result.pydantic
    print("\n=== STRUCTURED ===\nTitle:", s.title)
    for b in s.bullets:
        print(" -", b)
```

- [ ] **Step 2: Write the guardrail unit test (a fake TaskOutput)**

```python
# crewai_samples/tests/test_guardrail.py
import sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from pydantic import BaseModel

mod = importlib.import_module("04_structured_output")


class _Summary(BaseModel):
    title: str = "t"
    bullets: list[str] = []


class _FakeOutput:
    def __init__(self, bullets):
        self.pydantic = _Summary(bullets=bullets)


def test_guardrail_rejects_too_few_bullets():
    ok, _ = mod.summarize_guardrail(_FakeOutput(["a", "b"]))
    assert ok is False


def test_guardrail_accepts_valid_count():
    ok, _ = mod.summarize_guardrail(_FakeOutput(["a", "b", "c"]))
    assert ok is True
```

- [ ] **Step 3: Run the guardrail test**

Run: `cd crewai_samples && python -m pytest tests/test_guardrail.py -v`
Expected: 2 passed.

- [ ] **Step 4: Run the example through the proxy**

Run: `python crewai_samples/04_structured_output.py`
Expected: `=== STRUCTURED ===` with a title and 3–5 bullets. Exit 0.

- [ ] **Step 5: Commit**

```bash
git add crewai_samples/04_structured_output.py crewai_samples/tests/test_guardrail.py
git commit -m "feat: CrewAI example 04 — structured output + guardrail"
```

---

## Task 7: Example 05 — hierarchical process (manager + delegation)

**Files:**
- Create: `crewai_samples/05_hierarchical_process.py`

**Interfaces:**
- Consumes: `config.get_crew_llm`.

- [ ] **Step 1: Write the example**

```python
"""CrewAI Sample 05: Hierarchical Process
=========================================
A manager agent (driven by manager_llm) plans, delegates to specialists, and
validates results. Tasks are NOT pre-assigned to workers — the manager routes
them. This is CrewAI's built-in orchestrator-worker pattern.

Concepts:
  - process=Process.hierarchical  (requires manager_llm OR manager_agent)
  - allow_delegation on workers / the auto-manager

Run:
  python crewai_samples/05_hierarchical_process.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process

llm = get_crew_llm(temperature=0.3)

researcher = Agent(
    role="Researcher", goal="Find facts on demand",
    backstory="You dig up accurate facts when asked.",
    llm=llm, allow_delegation=False, verbose=True,
)
writer = Agent(
    role="Writer", goal="Write clear prose on demand",
    backstory="You write crisp copy from facts you are given.",
    llm=llm, allow_delegation=False, verbose=True,
)

project = Task(
    description=(
        "Produce a short briefing on {topic}: gather the key facts, then write "
        "a 1-paragraph executive summary."
    ),
    expected_output="A one-paragraph executive summary grounded in real facts.",
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[project],
    process=Process.hierarchical,
    manager_llm=get_crew_llm(temperature=0),
    verbose=True,
)

if __name__ == "__main__":
    print("\n=== RESULT ===\n", crew.kickoff(inputs={"topic": "edge AI"}).raw)
```

- [ ] **Step 2: Run through the proxy**

Run: `python crewai_samples/05_hierarchical_process.py`
Expected: verbose logs show the manager delegating to Researcher then Writer; a final summary paragraph. Exit 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/05_hierarchical_process.py
git commit -m "feat: CrewAI example 05 — hierarchical process with manager"
```

---

## Task 8: Example 06 — Flows (state, routing, plot)

Deliberately **no LLM** — teaches Flow mechanics deterministically and fast. Routing logic is extracted into a pure function so it can be unit-tested.

**Files:**
- Create: `crewai_samples/06_flows.py`
- Create: `crewai_samples/tests/test_flow_routing.py`

**Interfaces:**
- Produces: `decide(score: int) -> str` (returns `"high"`/`"low"`), reused by the router.

- [ ] **Step 1: Write the flow**

```python
"""CrewAI Sample 06: Flows
==========================
Flows are deterministic, event-driven orchestration with typed state — the
counterpart to autonomous Crews. This one uses NO LLM so the mechanics are
crystal clear and instant.

Concepts:
  - Flow[StateModel] with a Pydantic state (self.state.x)
  - @start() entry, @listen(step) chaining, @router(step) -> label
  - @listen("label") branches on the router's returned label
  - flow.plot("name") -> interactive HTML diagram

Run:
  python crewai_samples/06_flows.py
"""
from crewai.flow.flow import Flow, listen, start, router
from pydantic import BaseModel


def decide(score: int) -> str:
    """Pure routing rule, unit-tested separately."""
    return "high" if score >= 5 else "low"


class ReviewState(BaseModel):
    text: str = ""
    score: int = 0
    verdict: str = ""


class ReviewFlow(Flow[ReviewState]):
    @start()
    def ingest(self):
        self.state.text = "CrewAI flows are great great great"

    @listen(ingest)
    def score_it(self):
        # deterministic "score" = count of the word "great"
        self.state.score = self.state.text.lower().split().count("great")

    @router(score_it)
    def route(self):
        return decide(self.state.score)

    @listen("high")
    def on_high(self):
        self.state.verdict = f"HIGH ({self.state.score})"
        return self.state.verdict

    @listen("low")
    def on_low(self):
        self.state.verdict = f"LOW ({self.state.score})"
        return self.state.verdict


if __name__ == "__main__":
    flow = ReviewFlow()
    flow.plot("crewai_samples/06_flow_plot")  # writes 06_flow_plot.html
    result = flow.kickoff()
    print("\n=== FLOW RESULT ===")
    print("verdict:", result)
    print("final state:", flow.state)
```

- [ ] **Step 2: Write the routing unit test**

```python
# crewai_samples/tests/test_flow_routing.py
import sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
mod = importlib.import_module("06_flows")


def test_decide_high():
    assert mod.decide(5) == "high"
    assert mod.decide(9) == "high"


def test_decide_low():
    assert mod.decide(4) == "low"
    assert mod.decide(0) == "low"
```

- [ ] **Step 3: Run the routing test**

Run: `cd crewai_samples && python -m pytest tests/test_flow_routing.py -v`
Expected: 2 passed.

- [ ] **Step 4: Run the flow**

Run: `python crewai_samples/06_flows.py`
Expected: prints `verdict: HIGH (3)`... wait — "great great great" → score 3 → `LOW (3)`; final state shows verdict. A `06_flow_plot.html` is created. Exit 0.

- [ ] **Step 5: Ignore the generated plot and commit**

```bash
echo "crewai_samples/*_plot.html" >> .gitignore
git add crewai_samples/06_flows.py crewai_samples/tests/test_flow_routing.py .gitignore
git commit -m "feat: CrewAI example 06 — flows (state, routing, plot)"
```

---

## Task 9: Example 07 — Flow embedding a Crew

**Files:**
- Create: `crewai_samples/07_flows_with_crews.py`

**Interfaces:**
- Consumes: `config.get_crew_llm`.

- [ ] **Step 1: Write the example**

```python
"""CrewAI Sample 07: Flow + Crew
================================
The recommended production pattern: a Flow controls structure and state, and
delegates an autonomous sub-task to a Crew via Crew.kickoff() inside a step.
This is the bridge to the capstone.

Run:
  python crewai_samples/07_flows_with_crews.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process
from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel

llm = get_crew_llm(temperature=0.4)


def build_writer_crew() -> Crew:
    writer = Agent(
        role="Tagline Writer", goal="Write a punchy product tagline",
        backstory="You craft memorable one-line taglines.",
        llm=llm, verbose=True,
    )
    task = Task(
        description="Write ONE punchy tagline for: {product}.",
        expected_output="A single tagline, no quotes.",
        agent=writer,
    )
    return Crew(agents=[writer], tasks=[task], process=Process.sequential, verbose=True)


class LaunchState(BaseModel):
    product: str = ""
    tagline: str = ""


class LaunchFlow(Flow[LaunchState]):
    @start()
    def set_product(self):
        self.state.product = "a privacy-first note-taking app"

    @listen(set_product)
    def make_tagline(self):
        result = build_writer_crew().kickoff(inputs={"product": self.state.product})
        self.state.tagline = result.raw
        return self.state.tagline


if __name__ == "__main__":
    flow = LaunchFlow()
    result = flow.kickoff()
    print("\n=== TAGLINE ===\n", result)
```

- [ ] **Step 2: Run through the proxy**

Run: `python crewai_samples/07_flows_with_crews.py`
Expected: crew verbose logs, then `=== TAGLINE ===` with one tagline. Exit 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/07_flows_with_crews.py
git commit -m "feat: CrewAI example 07 — flow embedding a crew"
```

---

## Task 10: Example 08 — Knowledge (RAG) + Memory

**Files:**
- Create: `crewai_samples/08_knowledge_and_memory.py`
- Create: `crewai_samples/knowledge/product_faq.md`

**Interfaces:**
- Consumes: `config.get_crew_llm`, `config.get_crew_embedder`.

- [ ] **Step 1: Create the local knowledge file**

`crewai_samples/knowledge/product_faq.md`:

```markdown
# NimbusNotes FAQ
- NimbusNotes stores all notes encrypted end-to-end.
- The free tier allows 100 notes; Pro is unlimited.
- Export formats: Markdown and PDF.
- Support email: help@nimbusnotes.example.
```

- [ ] **Step 2: Write the example**

```python
"""CrewAI Sample 08: Knowledge (RAG) + Memory
==============================================
  - knowledge_sources=[...]  -> built-in RAG over local ./knowledge files
  - memory=True              -> persistent cross-run memory (LanceDB)
  - embedder=get_crew_embedder() routes embeddings through the proxy

NOTE: run from THIS directory so CrewAI finds ./knowledge and ./.crewai:
  cd crewai_samples && python 08_knowledge_and_memory.py
"""
from config import get_crew_llm, get_crew_embedder
from crewai import Agent, Task, Crew, Process
from crewai.knowledge.source.text_file_knowledge_source import TextFileKnowledgeSource

llm = get_crew_llm(temperature=0)
faq = TextFileKnowledgeSource(file_paths=["product_faq.md"])

support = Agent(
    role="NimbusNotes Support",
    goal="Answer questions strictly from the product knowledge",
    backstory="You answer only from the FAQ; if unknown, say so.",
    llm=llm, verbose=True,
)

task = Task(
    description="Answer the customer question: {question}",
    expected_output="A short, accurate answer grounded in the FAQ.",
    agent=support,
)

crew = Crew(
    agents=[support],
    tasks=[task],
    process=Process.sequential,
    knowledge_sources=[faq],
    memory=True,
    embedder=get_crew_embedder(),
    verbose=True,
)

if __name__ == "__main__":
    for q in ["What export formats are supported?", "How many notes on the free tier?"]:
        print(f"\nQ: {q}\nA:", crew.kickoff(inputs={"question": q}).raw)
```

- [ ] **Step 3: Run from the example's directory**

Run: `cd crewai_samples && python 08_knowledge_and_memory.py`
Expected: answers mention `Markdown and PDF` and `100`. No OpenAI-auth error (embeddings went via proxy). A `.crewai/` dir is created. Exit 0.
If embeddings fail: switch `get_crew_embedder()` to the `sentence-transformer` fallback (Task 1, Step 5), `pip install sentence-transformers`, re-run.

- [ ] **Step 4: Ignore generated stores and commit**

```bash
echo "crewai_samples/**/.crewai/" >> .gitignore
echo "crewai_samples/.crewai/" >> .gitignore
git add crewai_samples/08_knowledge_and_memory.py crewai_samples/knowledge/product_faq.md .gitignore
git commit -m "feat: CrewAI example 08 — knowledge (RAG) + memory via proxy embedder"
```

---

## Task 11: Example 09 — project-style CLI demo (JSONC + classic YAML)

**Files:**
- Create: `crewai_samples/09_project_style_demo/README.md`
- Create: `crewai_samples/09_project_style_demo/jsonc_crew/` (trimmed scaffold)
- Create: `crewai_samples/09_project_style_demo/classic_crew/` (trimmed scaffold)

**Interfaces:** none (documentation/demo only).

- [ ] **Step 1: Generate both scaffolds in a temp dir**

```bash
cd /tmp
crewai create crew demo_jsonc          # JSONC-first (default)
crewai create crew demo_classic --classic   # YAML + @CrewBase
```
If `crewai create` prompts for a provider/model/key, pick OpenAI and enter any placeholder (the files get overwritten/annotated; we won't run them).

- [ ] **Step 2: Copy the illustrative files into the demo dir (trim venvs/locks)**

```bash
mkdir -p crewai_samples/09_project_style_demo/jsonc_crew crewai_samples/09_project_style_demo/classic_crew
# JSONC layout: crew.jsonc + agents/*.jsonc + pyproject.toml
cp /tmp/demo_jsonc/crew.jsonc crewai_samples/09_project_style_demo/jsonc_crew/ 2>/dev/null || true
cp -R /tmp/demo_jsonc/agents crewai_samples/09_project_style_demo/jsonc_crew/ 2>/dev/null || true
cp /tmp/demo_jsonc/pyproject.toml crewai_samples/09_project_style_demo/jsonc_crew/ 2>/dev/null || true
# Classic layout: src/.../config/*.yaml + crew.py
cp -R /tmp/demo_classic/src crewai_samples/09_project_style_demo/classic_crew/ 2>/dev/null || true
cp /tmp/demo_classic/pyproject.toml crewai_samples/09_project_style_demo/classic_crew/ 2>/dev/null || true
```
Manually delete any `.venv`, `uv.lock`, or large generated dirs that came along. Keep only `crew.jsonc`, `agents/*.jsonc`, `config/agents.yaml`, `config/tasks.yaml`, `crew.py`, `main.py`, `pyproject.toml`.

- [ ] **Step 3: Write the walkthrough README**

`crewai_samples/09_project_style_demo/README.md` — explain (with the actual generated files as reference): the two scaffolds (`crewai create crew x` JSONC-first vs `--classic` YAML+`@CrewBase`); how `crew.jsonc`/`agents/*.jsonc` map to `agents.yaml`/`tasks.yaml` + the `@CrewBase`/`@agent`/`@task`/`@crew` decorators; and the run commands `crewai install` then `crewai run` (which runs both crews and flows). Note these are reference artifacts — the runnable, proxy-wired examples are the pure-Python `01`–`08`.

- [ ] **Step 4: Commit**

```bash
git add crewai_samples/09_project_style_demo/
git commit -m "docs: CrewAI example 09 — project-style CLI scaffolds (JSONC + classic)"
```

---

## Task 12: Capstone — state, pure triage logic, knowledge, tickets

**Files:**
- Create: `crewai_samples/capstone_support_triage/triage_logic.py`
- Create: `crewai_samples/capstone_support_triage/sample_tickets.py`
- Create: `crewai_samples/capstone_support_triage/knowledge/support_kb.md`
- Create: `crewai_samples/capstone_support_triage/tests/test_triage_logic.py`
- Create: `crewai_samples/capstone_support_triage/tests/__init__.py`

**Interfaces:**
- Produces:
  - `decide_route(confidence: float, threshold: float = 0.7) -> str` → `"auto"` | `"human"`
  - `request_human_decision(category: str, draft: str, auto_approve: bool) -> str` → `"approve"` | `"escalate"`
  - `SAMPLE_TICKETS: list[str]`

- [ ] **Step 1: Write the knowledge base**

`crewai_samples/capstone_support_triage/knowledge/support_kb.md`:

```markdown
# Acme Cloud Support KB
## Billing
- Invoices are issued on the 1st of each month. Refunds take 5-7 business days.
- To change a plan, go to Settings > Billing > Change Plan.
## Technical
- If uploads fail, check the 2 GB per-file limit and retry over HTTPS.
- API rate limit is 100 requests/minute; 429 means slow down.
## Account
- Reset a password via the "Forgot password" link; reset emails expire in 1 hour.
- Account deletion is permanent and processed within 30 days.
```

- [ ] **Step 2: Write `sample_tickets.py`**

```python
"""Demo support tickets for the triage capstone."""
SAMPLE_TICKETS = [
    "My file upload keeps failing — it's a 1.5 GB video. What's wrong?",
    "I want a refund for last month's invoice. How long does it take?",
    "The product gained sentience and is demanding a raise.",  # off-KB → low confidence
]
```

- [ ] **Step 3: Write the failing triage-logic test**

```python
# crewai_samples/capstone_support_triage/tests/test_triage_logic.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from triage_logic import decide_route, request_human_decision


def test_route_auto_when_confident():
    assert decide_route(0.9) == "auto"


def test_route_human_when_unsure():
    assert decide_route(0.4) == "human"


def test_human_decision_auto_approve_escalates():
    assert request_human_decision("Account", "draft", auto_approve=True) == "escalate"
```

- [ ] **Step 4: Run it (expect failure — module missing)**

Run: `cd crewai_samples/capstone_support_triage && python -m pytest tests/test_triage_logic.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'triage_logic'`.

- [ ] **Step 5: Write `triage_logic.py`**

```python
"""Pure, LLM-free triage helpers (unit-tested)."""


def decide_route(confidence: float, threshold: float = 0.7) -> str:
    """Route to automatic resolution if confident, else to a human."""
    return "auto" if confidence >= threshold else "human"


def request_human_decision(category: str, draft: str, auto_approve: bool) -> str:
    """Ask a human to approve the draft or escalate.

    In non-interactive demo runs (auto_approve=True) we conservatively escalate
    low-confidence tickets rather than auto-sending. Interactively, prompt.
    """
    if auto_approve:
        return "escalate"
    print(f"\n[HUMAN REVIEW] category={category}\nDraft answer:\n{draft}\n")
    answer = input("Approve this answer? (y/N): ").strip().lower()
    return "approve" if answer == "y" else "escalate"
```

- [ ] **Step 6: Run the test (expect PASS)**

Run: `cd crewai_samples/capstone_support_triage && python -m pytest tests/test_triage_logic.py -v`
Expected: 3 passed.

- [ ] **Step 7: Commit**

```bash
git add crewai_samples/capstone_support_triage/triage_logic.py \
        crewai_samples/capstone_support_triage/sample_tickets.py \
        crewai_samples/capstone_support_triage/knowledge/support_kb.md \
        crewai_samples/capstone_support_triage/tests/
git commit -m "feat: capstone — triage logic, sample tickets, support KB"
```

---

## Task 13: Capstone — classifier crew

**Files:**
- Create: `crewai_samples/capstone_support_triage/crews/__init__.py` (empty)
- Create: `crewai_samples/capstone_support_triage/crews/classifier_crew.py`

**Interfaces:**
- Consumes: `config.get_crew_llm` (the capstone adds the samples dir to `sys.path`; see Task 15).
- Produces:
  - `class Classification(BaseModel): category: str; confidence: float; reason: str`
  - `class ClassifierCrew: def crew(self) -> Crew` (final task uses `output_pydantic=Classification`)

- [ ] **Step 1: Write the classifier crew**

```python
"""Classifier crew: categorize a support ticket with a confidence score."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))  # crewai_samples/
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process
from pydantic import BaseModel


class Classification(BaseModel):
    category: str   # Billing | Technical | Account | Other
    confidence: float  # 0.0 - 1.0
    reason: str


class ClassifierCrew:
    def crew(self) -> Crew:
        llm = get_crew_llm(temperature=0)
        classifier = Agent(
            role="Support Triage Classifier",
            goal="Classify tickets into Billing, Technical, Account, or Other",
            backstory="You quickly and honestly categorize tickets, with calibrated confidence.",
            llm=llm, verbose=True,
        )
        task = Task(
            description=(
                "Classify this support ticket into exactly one category "
                "(Billing, Technical, Account, Other) and give a confidence 0-1 "
                "and a one-line reason.\n\nTICKET: {ticket}"
            ),
            expected_output="A category, confidence (0-1), and reason.",
            agent=classifier,
            output_pydantic=Classification,
        )
        return Crew(agents=[classifier], tasks=[task], process=Process.sequential, verbose=True)
```

- [ ] **Step 2: Smoke-run it standalone through the proxy**

Run: `cd crewai_samples/capstone_support_triage && python -c "from crews.classifier_crew import ClassifierCrew; r=ClassifierCrew().crew().kickoff(inputs={'ticket':'I want a refund'}); print(r.pydantic)"`
Expected: prints a `Classification` with `category='Billing'` and a confidence. Exit 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/capstone_support_triage/crews/__init__.py \
        crewai_samples/capstone_support_triage/crews/classifier_crew.py
git commit -m "feat: capstone — classifier crew (Pydantic Classification output)"
```

---

## Task 14: Capstone — resolver crew (knowledge + guardrail)

**Files:**
- Create: `crewai_samples/capstone_support_triage/crews/resolver_crew.py`

**Interfaces:**
- Consumes: `config.get_crew_llm`, `config.get_crew_embedder`, the `knowledge/support_kb.md` file.
- Produces: `class ResolverCrew: def crew(self) -> Crew` (knowledge-backed; non-empty-answer guardrail).

- [ ] **Step 1: Write the resolver crew**

```python
"""Resolver crew: draft an answer grounded in the support KB."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))  # crewai_samples/
from config import get_crew_llm, get_crew_embedder
from crewai import Agent, Task, Crew, Process
from crewai.knowledge.source.text_file_knowledge_source import TextFileKnowledgeSource


def _answer_guardrail(output):
    """Reject empty/too-short answers so the agent retries."""
    text = (output.raw or "").strip()
    if len(text) < 20:
        return (False, "Answer is too short; give a complete, grounded response.")
    return (True, output)


class ResolverCrew:
    def crew(self) -> Crew:
        llm = get_crew_llm(temperature=0.2)
        kb = TextFileKnowledgeSource(file_paths=["support_kb.md"])
        resolver = Agent(
            role="Support Resolver",
            goal="Answer the ticket accurately using ONLY the support KB",
            backstory="You resolve tickets strictly from the KB; if not covered, say it needs escalation.",
            llm=llm, verbose=True,
        )
        task = Task(
            description="Resolve this {category} ticket using the KB:\n\n{ticket}",
            expected_output="A complete, accurate answer grounded in the KB.",
            agent=resolver,
            guardrail=_answer_guardrail,
            guardrail_max_retries=2,
        )
        return Crew(
            agents=[resolver], tasks=[task], process=Process.sequential,
            knowledge_sources=[kb], embedder=get_crew_embedder(), verbose=True,
        )
```

- [ ] **Step 2: Smoke-run it standalone**

Run: `cd crewai_samples/capstone_support_triage && python -c "from crews.resolver_crew import ResolverCrew; print(ResolverCrew().crew().kickoff(inputs={'category':'Billing','ticket':'How long do refunds take?'}).raw)"`
Expected: answer mentions `5-7 business days`. No embedder auth error. Exit 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/capstone_support_triage/crews/resolver_crew.py
git commit -m "feat: capstone — resolver crew (knowledge-backed + guardrail)"
```

---

## Task 15: Capstone — the orchestrating Flow (wire it all together)

**Files:**
- Create: `crewai_samples/capstone_support_triage/main.py`

**Interfaces:**
- Consumes: `ClassifierCrew`, `ResolverCrew`, `Classification`, `decide_route`, `request_human_decision`, `SAMPLE_TICKETS`.

- [ ] **Step 1: Write the flow**

```python
"""Support-Triage Capstone — a Flow orchestrating two Crews.

Pipeline:
  ingest -> classify (ClassifierCrew -> Classification)
         -> @router decide_route(confidence):
              auto  -> resolve (ResolverCrew, knowledge/RAG, guardrail)
              human -> request_human_decision -> resolve OR escalate
         -> finalize (print resolution)

Run from THIS directory (knowledge/ and .crewai/ are resolved relative to cwd):
  cd crewai_samples/capstone_support_triage
  python main.py                 # interactive human review for low-confidence
  AUTO_APPROVE=1 python main.py  # non-interactive: low-confidence auto-escalates
"""
import os
from pydantic import BaseModel
from crewai.flow.flow import Flow, listen, start, router

from crews.classifier_crew import ClassifierCrew, Classification
from crews.resolver_crew import ResolverCrew
from triage_logic import decide_route, request_human_decision
from sample_tickets import SAMPLE_TICKETS

AUTO_APPROVE = os.environ.get("AUTO_APPROVE") == "1"


class TriageState(BaseModel):
    ticket: str = ""
    category: str = ""
    confidence: float = 0.0
    resolution: str = ""


class SupportTriageFlow(Flow[TriageState]):
    @start()
    def classify(self):
        result = ClassifierCrew().crew().kickoff(inputs={"ticket": self.state.ticket})
        c: Classification = result.pydantic
        self.state.category = c.category
        self.state.confidence = c.confidence

    @router(classify)
    def route(self):
        return decide_route(self.state.confidence)

    @listen("auto")
    def resolve(self):
        ans = ResolverCrew().crew().kickoff(
            inputs={"category": self.state.category, "ticket": self.state.ticket}
        )
        self.state.resolution = ans.raw
        return self.state.resolution

    @listen("human")
    def human_gate(self):
        # draft an answer first, then ask a human to approve or escalate
        draft = ResolverCrew().crew().kickoff(
            inputs={"category": self.state.category, "ticket": self.state.ticket}
        ).raw
        decision = request_human_decision(self.state.category, draft, AUTO_APPROVE)
        self.state.resolution = draft if decision == "approve" else (
            f"ESCALATED to a human agent. Draft for reference:\n{draft}"
        )
        return self.state.resolution


def run_one(ticket: str):
    flow = SupportTriageFlow()
    flow.state.ticket = ticket
    flow.kickoff()
    print("\n" + "=" * 70)
    print(f"TICKET: {ticket}")
    print(f"CATEGORY: {flow.state.category}  CONFIDENCE: {flow.state.confidence:.2f}")
    print(f"RESOLUTION:\n{flow.state.resolution}")


if __name__ == "__main__":
    for t in SAMPLE_TICKETS:
        run_one(t)
```

- [ ] **Step 2: Run the capstone non-interactively through the proxy**

Run: `cd crewai_samples/capstone_support_triage && AUTO_APPROVE=1 python main.py`
Expected: three blocks. Ticket 1 → Technical, answer about the 2 GB limit. Ticket 2 → Billing, refund 5–7 days. Ticket 3 (sentience) → low confidence → `ESCALATED`. Exit 0.

- [ ] **Step 3: Commit**

```bash
git add crewai_samples/capstone_support_triage/main.py
git commit -m "feat: capstone — SupportTriageFlow wiring classifier + resolver + HITL"
```

---

## Task 16: Documentation

**Files:**
- Create: `crewai_samples/README.md`
- Modify: `README.md` (root) — add a CrewAI-track pointer
- Delete: `crewai_samples/SPIKE_NOTES.md` (fold key findings into the README)

**Interfaces:** none.

- [ ] **Step 1: Write `crewai_samples/README.md`**

Include: one-paragraph intro (standalone framework; Crews = intelligence, Flows = backbone); **setup** (`python3 -m venv venv-crewai`, activate, `pip install -r requirements-crewai.txt`, reuse root `.env`); **run instructions** per example (note 08 and the capstone run from their own dir); the LangChain↔CrewAI mapping table (01–08 + capstone vs. the root `01`–`13`); the proxy/embedder note from the spike; and how to switch provider via `get_crew_llm("...")`.

- [ ] **Step 2: Add a pointer in the root `README.md`**

Add a short "CrewAI track" subsection near the Pydantic AI track reference, linking to `crewai_samples/README.md` and noting the separate `venv-crewai`.

- [ ] **Step 3: Remove the spike notes file**

```bash
git rm crewai_samples/SPIKE_NOTES.md
```

- [ ] **Step 4: Run the whole pytest suite once**

Run: `cd crewai_samples && python -m pytest -v`
Expected: all helper tests pass (config, tools, guardrail, flow routing, triage logic).

- [ ] **Step 5: Commit**

```bash
git add crewai_samples/README.md README.md
git commit -m "docs: CrewAI track README + root pointer; remove spike notes"
```

---

## Self-Review

**1. Spec coverage:**
- Numbered examples (8, one concept each) → Tasks 3–10 ✓
- Single switchable provider → Task 2 `get_crew_llm` + test ✓
- No observability → no task adds it; `verbose=True` only ✓
- Project/CLI demo (JSONC + classic) → Task 11 ✓
- Capstone (Flow + crews + router + knowledge/RAG + guardrail + HITL + memory) → Tasks 12–15 ✓
- Isolation (venv-crewai + requirements-crewai.txt) → Task 1 + README ✓
- Proxy LLM (`base_url`, `openai/` prefix) → Global Constraints + Task 1 spike + Task 2 ✓
- Embedder-through-proxy risk + fallback → Task 1 Steps 4–5, Task 10 Step 3 ✓
- Phase-0 spike, version pins → Task 1 ✓
- HITL non-interactive concern → Task 12 `request_human_decision(auto_approve)` + Task 15 `AUTO_APPROVE` ✓
- Docs → Task 16 ✓

**2. Placeholder scan:** No "TBD/TODO". The only deferred values (resolved version pins, embedder confirmation) are produced by Task 1's spike before any dependent task runs, with a concrete fallback specified — not placeholders.

**3. Type consistency:** `get_crew_llm`/`get_crew_embedder` signatures identical across all tasks. `Classification(category, confidence, reason)` defined in Task 13, consumed unchanged in Task 15. `decide_route`/`request_human_decision` signatures match between Task 12 (definition + tests) and Task 15 (use). `ClassifierCrew.crew()`/`ResolverCrew.crew()` return `Crew`, called as `.crew().kickoff(...)` consistently.

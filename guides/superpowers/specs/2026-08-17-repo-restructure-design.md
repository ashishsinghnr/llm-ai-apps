# Repo Restructure — Numbered Learning Tracks

> **⚠️ SUPERSEDED by [`2026-09-18-repo-restructure-design.md`](2026-09-18-repo-restructure-design.md).**
> Never implemented. Two of its premises proved wrong on re-examination: the
> three `config.py` files are already different (not copies to duplicate), and
> its "zero edits to sample code" invariant held only because it never changed
> nesting depth. Kept for history — do not execute this version.

**Date:** 2026-08-17
**Status:** Superseded, never implemented
**Model:** `ed-donner/agents` folder layout (numbered tracks + `guides/` + `setup/`)

## Problem

26 LangChain/LangGraph sample files sit loose in the repo root while every
other track (`crewai_samples/`, `pydantic_ai_samples/`, `learn_mcp/`,
`learn_ahp/`) lives in its own folder. The root is the first thing a reader
sees, and it currently gives no sense of learning order — a newcomer cannot
tell where to start or what follows what.

## Goal

Adopt the numbered-track convention from `ed-donner/agents` so the top-level
listing reads as a curriculum, without touching working environments or
running code.

Non-goals:

- Migrating to `uv` / `pyproject.toml` (the 3-venv split exists because
  CrewAI, PydanticAI, and LangChain have conflicting dependency pins).
- Refactoring sample code.
- Deduplicating `config.py` into a shared package.

## Target Structure

```
llmapps/
├── README.md                    # entry point, rewritten navigation
├── 1_foundations/               # LLM primitives, framework-agnostic
│   ├── config.py                #   copy
│   ├── 01_basic_llm.py          + 01_basic_llm_google.py
│   ├── 02_chains_lcel.py        + 02_chains_lcel_google.py
│   └── 03_memory_chat.py        + 03_memory_chat_google.py
├── 2_langchain_langgraph/       # agents, graphs, RAG
│   ├── config.py                #   moved from root
│   ├── 04_agent_tools.py … 13_evaluator_optimizer.py (+ _google variants)
│   ├── studio_graphs.py
│   └── langgraph.json
├── 3_crewai/                    # ← crewai_samples/
├── 4_pydantic_ai/               # ← pydantic_ai_samples/
├── learn_mcp/                   # UNCHANGED — live MCP server package
├── learn_ahp/                   # UNCHANGED — importable package
├── guides/                      # ← docs/
│   ├── README.md                # new: doc map + spec-path note
│   ├── ARCHITECTURE.md
│   ├── BLOG.md
│   ├── blog-mcp-mental-models.md
│   ├── interview-prep/
│   └── superpowers/{specs,plans}/
├── setup/
│   ├── README.md                # new: which venv ↔ which track
│   ├── requirements.txt
│   ├── requirements-crewai.txt
│   └── requirements-pai.txt
├── newrelic.ini
└── venv/, venv-crewai/, venv-pai/   # untouched
```

## Key Decisions

### Track names adapted, not copied

Folders are named for what this repo actually contains, not Ed's verbatim
list. Copying `2_openai` / `5_agent_frameworks` would create misleading or
empty folders.

### `learn_mcp/` and `learn_ahp/` stay at the root

Both are importable Python packages, invoked as `python -m learn_mcp.server`.
Python module names cannot begin with a digit, so `5_mcp/` is not a legal
package path — and the live `stock-analysis` MCP server registered in
`~/.claude.json` launches that exact module. Numbering them would break a
working server for a cosmetic gain. They keep their names and locations; the
numbered sequence covers the script-based tracks only.

### `config.py` travels with its track

Each track folder holds its own `config.py`, so `from config import
get_openai_llm` resolves when run from inside the track:

```
cd 2_langchain_langgraph && python 04_agent_tools.py
```

This requires **zero edits to sample code** and matches the pattern
`crewai_samples/` and `pydantic_ai_samples/` already use — both already carry
their own `config.py`.

Accepted cost: `1_foundations/config.py` and `2_langchain_langgraph/config.py`
are identical copies, so a change to LLM setup must be applied twice. This is
recorded in `setup/README.md` so it is not a silent trap. The alternatives
(a `sys.path` shim in 26 files, or an editable `llmcommon` package rewriting
every import) were rejected as more invasive than the duplication they avoid.

### `docs/` → `guides/` desyncs the spec path

Superpowers skills default to writing specs at `docs/superpowers/specs/`.
After the rename that path no longer exists, and a future spec write would
recreate a bare `docs/`. Mitigation: `guides/README.md` states the convention
explicitly, and the hardcoded `.../llmapps/docs/superpowers` entry in
`.claude/settings.json` is updated to `guides/`.

## Files Requiring Edits

Sample code is edited zero times. Only these change:

| File | Change |
|------|--------|
| `README.md` | 24 path references + structure diagram + run instructions |
| `guides/ARCHITECTURE.md` | path references |
| `guides/interview-prep/04-mcp-ahp.md` | relative links shift one level deeper (`../../learn_mcp/` → `../learn_mcp/`) |
| `.claude/settings.json` | `docs/superpowers` → `guides/superpowers` |
| `setup/README.md` | new file |
| `guides/README.md` | new file |

`langgraph.json` needs no content edit: its `./studio_graphs.py` references
stay valid because both files move into `2_langchain_langgraph/` together.
It is invoked from inside that folder (`cd 2_langchain_langgraph && langgraph dev`).

## Execution

All moves use `git mv` so history follows each file. The 7 gitignored
`__pycache__/` directories are deleted rather than moved.

Order matters — create destinations, move tracks, then fix docs:

1. `git mv` the 4 sample tracks into their numbered folders
2. Copy `config.py` into `1_foundations/`
3. `git mv docs guides`; move `ARCHITECTURE.md` + `BLOG.md` into it
4. Create `setup/`, `git mv` the 3 requirements files
5. Delete `__pycache__/` dirs
6. Rewrite `README.md`; fix paths in the 3 affected docs
7. Write `setup/README.md` and `guides/README.md`

## Verification

- `git status` shows renames (`R`), not delete+add pairs
- One sample runs per track:
  `cd 1_foundations && python 01_basic_llm.py`;
  same for `2_langchain_langgraph`, `3_crewai`, `4_pydantic_ai`
- `pytest 3_crewai/tests learn_mcp/tests` passes
- `python -m learn_mcp.server` still starts from the repo root
- `grep -rn 'crewai_samples\|pydantic_ai_samples\|docs/'` finds no stale
  references outside `venv*/` and `guides/superpowers/` history
- Every markdown link in `README.md` resolves to an existing path

## Rollback

The restructure is a single commit of pure moves plus doc edits.
`git revert` restores the previous layout; no environment or external config
(beyond the one `.claude/settings.json` line) is mutated.

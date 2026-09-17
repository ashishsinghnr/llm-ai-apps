# Repo Restructure — Numbered Learning Tracks (revised)

**Date:** 2026-09-18
**Status:** Approved, pending implementation
**Supersedes:** `2026-08-17-repo-restructure-design.md`
**Model:** `ed-donner/agents` folder layout (numbered tracks + `guides/` + `setup/`)

## Why this supersedes the 2026-08-17 spec

The earlier spec was approved but never executed. Re-examining the repo a month
later found two of its premises no longer hold:

1. **"`config.py` is copied into each track; duplication is an accepted cost."**
   Wrong. The three configs are already *different files* — 266 lines (root /
   LangChain), 69 (CrewAI), 396 (Pydantic AI). Each track already owns its
   config. There is no duplication to accept, and none to introduce.

2. **"Zero edits to sample code."** True only by accident. It holds because the
   old layout never changed nesting depth — see *Load-bearing constraints*
   below. Stated as an invariant it was hiding a real risk.

The earlier spec also predates `requirements-pai.txt`, `docs/interview-prep/`,
`docs/blog-mcp-mental-models.md`, `.env.example`, and three CrewAI samples
(`05_mcp_stock_analysis.py`, `06_cost_aware_crew.py`, `07_market_digest.py`).

## Problem

28 LangChain/LangGraph sample files sit loose in the repo root while every other
track lives in its own folder. The root is the first thing a reader sees, and it
gives no sense of learning order — a newcomer cannot tell where to start.

## Goal

Make the top-level listing read as a curriculum, without touching working
environments or running code.

Non-goals:

- Migrating to `uv` / `pyproject.toml` (the 3-venv split exists because CrewAI,
  PydanticAI, and LangChain have conflicting dependency pins).
- Refactoring sample code.
- Unifying the three `config.py` files — they are genuinely different.

## Load-bearing constraints

These are the facts that constrain the layout. Each was verified against the
working tree, not assumed.

### `parent.parent` pins nesting depth

Three CrewAI samples derive the repo root by walking up exactly one level:

```python
REPO_ROOT = Path(__file__).resolve().parent.parent      # 05, 06, 07
server_params = StdioServerParameters(
    command=str(MCP_PYTHON), args=["-m", "learn_mcp.server"], cwd=str(REPO_ROOT),
)
```

`learn_mcp/config.py:24` does the same (`_REPO_ROOT`). Any track that changes
nesting depth breaks the live `stock-analysis` MCP server — and it fails at
*subprocess-spawn* time, not import time, so nothing catches it until a sample
is actually run. **Every track in this design stays at depth 1.**

### `learn_mcp/` and `learn_ahp/` cannot be numbered

Both are importable packages invoked as `python -m learn_mcp.server`. Python
module names cannot begin with a digit, so `5_mcp/` is not a legal package path,
and the live server registered in `~/.claude.json` launches that exact module.

### `load_dotenv()` resolves against CWD

Root `config.py:33` calls bare `load_dotenv()`, which walks up from the current
working directory. It works today only because the file sits at the repo root.
Moving it into a track folder means `cd 1_langchain && python 01_basic_llm.py`
looks for `.env` in `1_langchain/` and finds nothing.

`pydantic_ai_samples/config.py:50` already solved this, with a comment saying
why: `load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))` —
*"so samples work regardless of the current working directory."* The restructure
adopts that proven pattern. This is the **only code edit in the whole change.**

## Target structure

```
llmapps/
├── README.md                    # rewritten navigation
├── 1_langchain/                 # 28 samples, 01–13 (+ _google variants)
│   ├── config.py                #   moved from root, one-line dotenv fix
│   ├── 01_basic_llm.py … 13_evaluator_optimizer.py
│   ├── studio_graphs.py
│   └── langgraph.json
├── 2_crewai/                    # ← crewai_samples/  (config.py + tests/ ride along)
├── 3_pydantic_ai/               # ← pydantic_ai_samples/
├── learn_mcp/                   # UNCHANGED — live MCP server package
├── learn_ahp/                   # UNCHANGED — importable package
├── guides/                      # ← docs/
│   ├── README.md                # new: doc map + spec-path note
│   ├── ARCHITECTURE.md          # ← root
│   ├── BLOG.md                  # ← root
│   ├── blog-mcp-mental-models.md
│   ├── interview-prep/
│   └── superpowers/{specs,plans}/
├── setup/
│   ├── README.md                # new: which venv ↔ which track
│   ├── requirements.txt
│   ├── requirements-crewai.txt
│   └── requirements-pai.txt
├── .env  .env.example
├── newrelic.ini                 # stays at root — see below
└── venv/, venv-crewai/, venv-pai/   # untouched
```

## Key decisions

### One LangChain track, not two

The old spec split 01–13 into `1_foundations/` (01–03) + `2_langchain_langgraph/`
(04–13). Rejected, for two reasons:

- All 28 samples import the **same** 266-line `config.py`. Splitting them is the
  one thing that would force a genuine config duplication — the exact cost the
  old spec claimed to be avoiding.
- 01–03 are not framework-agnostic. `02_chains_lcel.py` is LCEL, i.e. LangChain
  core. A folder named `1_foundations/` would misdescribe its contents.

The numbered filenames (`01_` … `13_`) already convey learning order *inside*
the folder. A second level of numbering adds nothing.

### `learn_mcp/` and `learn_ahp/` keep their names and places

Not an inconsistency to apologise for — a technical necessity (above). They are
also not side projects: at 12 and 6 files, `learn_mcp/` is the third-largest
track and three CrewAI samples depend on it. `README.md` and `guides/README.md`
state plainly that the numbered tracks are script-based curricula while these
two are importable packages.

### Each track keeps its own `config.py`

Already true for CrewAI and PydanticAI. After the move it is true uniformly,
with no file duplicated anywhere.

### `newrelic.ini` stays at the root

Roughly 26 sample docstrings document `NEW_RELIC_CONFIG_FILE=newrelic.ini` as a
bare relative filename. Moving it into `setup/` would invalidate every one of
those lines and require editing sample files. Left at the root, and the
run-instruction in `README.md` becomes
`NEW_RELIC_CONFIG_FILE=../newrelic.ini` for track-local runs.

### `langgraph.json` travels with the LangChain track

Its `./studio_graphs.py` reference stays valid because both files move into
`1_langchain/` together. Invoked as `cd 1_langchain && langgraph dev`.

### `docs/` → `guides/` desyncs the spec path

Superpowers skills default to writing specs at `docs/superpowers/specs/`. After
the rename that path no longer exists, and a future spec write would recreate a
bare `docs/`. Mitigations: `guides/README.md` states the convention, and the
`Bash(mkdir -p docs/superpowers/specs …)` entry in `.claude/settings.json:6` is
updated to `guides/`.

## Files requiring edits

| File | Change |
|------|--------|
| `1_langchain/config.py` | one line: explicit `..`-relative `load_dotenv` path |
| `README.md` | path references, structure diagram, run instructions |
| `guides/ARCHITECTURE.md` | path references incl. structure diagram |
| `guides/interview-prep/04-mcp-ahp.md` | relative links shift depth |
| `.claude/settings.json` | `docs/superpowers` → `guides/superpowers` |
| `setup/README.md`, `guides/README.md` | new files |

Sample `.py` files: **zero edits.**

## Execution

Two commits.

**Commit 1 — prep.** Commit the untracked work as-is: `learn_mcp/`,
`learn_ahp/`, `pydantic_ai_samples/`, the three new CrewAI samples,
`.env.example`, `requirements-pai.txt`, `docs/interview-prep/`,
`docs/blog-mcp-mental-models.md`, `.claude/settings.json`,
`.claude/skills/langfuse/`. Add `.DS_Store` to `.gitignore`. This exists so the
restructure can use real `git mv` and have history follow every file.

**Commit 2 — restructure.** Pure moves plus the doc edits above:

1. `git mv` the 28 root samples + `config.py` + `studio_graphs.py` +
   `langgraph.json` into `1_langchain/`
2. `git mv crewai_samples 2_crewai`; `git mv pydantic_ai_samples 3_pydantic_ai`
3. `git mv docs guides`; `git mv ARCHITECTURE.md BLOG.md guides/`
4. `mkdir setup`; `git mv` the 3 requirements files into it
5. Delete `__pycache__/` dirs (gitignored; not moved)
6. Apply the `config.py` dotenv fix
7. Rewrite `README.md`; fix paths in the affected guides + `settings.json`
8. Write `setup/README.md` and `guides/README.md`

## Verification

- `git status` shows renames (`R`), not delete+add pairs
- `git diff --stat HEAD~1 -- '*/[01]*.py'` shows no sample content changed
- One sample runs per track, from inside the track folder:
  `cd 1_langchain && python 01_basic_llm.py`; same for `2_crewai`,
  `3_pydantic_ai`
- `.env` still resolves after the move (asserts the dotenv fix)
- `pytest 2_crewai/tests learn_mcp/tests` passes
- `python -m learn_mcp.server` still starts from the repo root
- `cd 2_crewai && python 05_mcp_stock_analysis.py` — asserts `parent.parent`
  still reaches the repo root and the MCP subprocess spawns
- `grep -rn 'crewai_samples\|pydantic_ai_samples\|docs/'` finds no stale
  references outside `venv*/` and `guides/superpowers/` history
- Every markdown link in `README.md` resolves

## Rollback

`git revert` of commit 2 restores the previous layout. No environment or
external config is mutated beyond the one `.claude/settings.json` line.

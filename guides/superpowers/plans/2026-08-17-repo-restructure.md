# Repo Restructure — Numbered Learning Tracks — Implementation Plan

> **⚠️ SUPERSEDED — DO NOT EXECUTE.** This plan implements the withdrawn
> [`2026-08-17` spec](../specs/2026-08-17-repo-restructure-design.md). The
> restructure actually shipped on 2026-09-18 per
> [`2026-09-18-repo-restructure-design.md`](../specs/2026-09-18-repo-restructure-design.md),
> with a different track layout (`1_langchain/` as one folder, not
> `1_foundations` + `2_langchain_langgraph`). Kept for history only.
>
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize the repo into numbered learning-track folders (`1_foundations`, `2_langchain_langgraph`, `3_crewai`, `4_pydantic_ai`) plus `guides/` and `setup/`, without editing any sample code or breaking the live MCP server.

**Architecture:** Pure file relocation via `git mv` so history follows each file. Each track carries its own `config.py`, so `from config import ...` resolves when a sample is run from inside its track folder — the pattern `crewai_samples/` and `pydantic_ai_samples/` already use. `learn_mcp/` and `learn_ahp/` stay at the repo root because they are importable Python packages and module names cannot begin with a digit. Documentation path references are then repaired.

**Tech Stack:** git, Python 3.x, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-08-17-repo-restructure-design.md` (moves to `guides/superpowers/specs/` in Task 5)

## Global Constraints

- **Zero edits to sample `.py` files.** No import lines, no `sys.path` shims. If a task appears to require editing a sample, stop and report.
- **All moves use `git mv`**, never `mv` + `git add`, so `git status` reports renames (`R`).
- **`learn_mcp/` and `learn_ahp/` must not move or be renamed.** `python -m learn_mcp.server` is registered in `~/.claude.json` for the live `stock-analysis` MCP server.
- **`~/.claude.json` must not be edited.** It is outside the repo.
- **The 3 venvs (`venv/`, `venv-crewai/`, `venv-pai/`) must not move or be modified.**
- **Historical records in `superpowers/plans/` and `superpowers/specs/` keep their original path references** — they document past decisions. Only the 2026-08-17 spec (this restructure) may be updated, and only if it contains a stale path.
- **Track folder names, verbatim:** `1_foundations`, `2_langchain_langgraph`, `3_crewai`, `4_pydantic_ai`, `guides`, `setup`.
- **Commit after each task.** One task = one commit.

---

### Task 1: Create `1_foundations/` and `2_langchain_langgraph/`

Splits the 26 root LangChain samples into basics (01–03) and framework patterns (04–13). `config.py` is **copied** into `1_foundations/` and **moved** into `2_langchain_langgraph/`, so both tracks run standalone.

**Files:**
- Create: `1_foundations/` containing 6 samples + `config.py`
- Create: `2_langchain_langgraph/` containing 20 samples + `studio_graphs.py` + `langgraph.json` + `config.py`
- Move: 26 root `.py` samples, `config.py`, `studio_graphs.py`, `langgraph.json`

**Interfaces:**
- Produces: `1_foundations/config.py` and `2_langchain_langgraph/config.py`, both exposing `get_openai_llm()`, `get_google_llm()`, `get_embeddings()`, `langfuse_config()` — consumed by every sample in those folders via bare `from config import ...`.

- [ ] **Step 1: Record the pre-restructure commit, then create the two track directories**

Task 6 verification and the rollback procedure both read this file.

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
git rev-parse HEAD > /tmp/llmapps-restructure-base
cat /tmp/llmapps-restructure-base
mkdir -p 1_foundations 2_langchain_langgraph
```

- [ ] **Step 2: Move samples 01–03 (with google variants) into `1_foundations/`**

```bash
git mv 01_basic_llm.py 01_basic_llm_google.py \
       02_chains_lcel.py 02_chains_lcel_google.py \
       03_memory_chat.py 03_memory_chat_google.py \
       1_foundations/
```

- [ ] **Step 3: Move samples 04–13 (with google variants) into `2_langchain_langgraph/`**

```bash
git mv 04_agent_tools.py 04_agent_tools_google.py \
       05_multi_agent.py 05_multi_agent_google.py \
       06_streaming.py 06_streaming_google.py \
       07_langgraph.py 07_langgraph_google.py \
       08_rag.py 08_rag_google.py \
       09_structured_output.py 09_structured_output_google.py \
       10_agentic_rag.py 10_agentic_rag_google.py \
       11_human_in_the_loop.py 11_human_in_the_loop_google.py \
       12_orchestrator_worker.py 12_orchestrator_worker_google.py \
       13_evaluator_optimizer.py 13_evaluator_optimizer_google.py \
       2_langchain_langgraph/
```

- [ ] **Step 4: Move `studio_graphs.py` and `langgraph.json` into `2_langchain_langgraph/`**

`langgraph.json` references `./studio_graphs.py`, so both move together and the JSON needs no content edit.

```bash
git mv studio_graphs.py langgraph.json 2_langchain_langgraph/
```

- [ ] **Step 5: Move `config.py` into `2_langchain_langgraph/`, then copy it into `1_foundations/`**

```bash
git mv config.py 2_langchain_langgraph/config.py
cp 2_langchain_langgraph/config.py 1_foundations/config.py
git add 1_foundations/config.py
```

- [ ] **Step 6: Verify the two folders have the expected file counts**

```bash
ls 1_foundations/ | wc -l          # expect 7  (6 samples + config.py)
ls 2_langchain_langgraph/ | wc -l  # expect 23 (20 samples + studio_graphs + langgraph.json + config.py)
ls /Users/ashishsingh/Documents/CodeWorkSpace/llmapps/*.py 2>/dev/null | wc -l  # expect 0
```

Expected: `7`, `23`, `0`. A non-zero third count means a sample was left behind.

- [ ] **Step 7: Verify imports resolve from inside each track**

This is the real test of the design — the import must work with no code edit.

```bash
cd 1_foundations && python -c "import config; print('foundations config OK')" && cd ..
cd 2_langchain_langgraph && python -c "import config; print('langgraph config OK')" && cd ..
```

Expected: both print OK. An `ImportError` means `config.py` did not land in that folder.

If `python` resolves to the wrong interpreter, use `./venv/bin/python` instead.

- [ ] **Step 8: Verify git recorded renames, not delete+add**

```bash
git status --short | grep -c "^R"    # expect 27 (26 samples + studio_graphs) or more
git status --short | grep "^A"       # expect only 1_foundations/config.py
```

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "refactor: split LangChain samples into 1_foundations + 2_langchain_langgraph

config.py travels with each track so samples keep working with no
import edits. langgraph.json moves alongside studio_graphs.py."
```

---

### Task 2: Rename `crewai_samples/` → `3_crewai/` and `pydantic_ai_samples/` → `4_pydantic_ai/`

Both already carry their own `config.py`, so these are single-command renames with no import impact.

**Files:**
- Move: `crewai_samples/` → `3_crewai/` (includes `config.py`, `tools.py`, `tests/`, `SPIKE_NOTES.md`, 7 samples)
- Move: `pydantic_ai_samples/` → `4_pydantic_ai/` (includes `config.py`, `README.md`, 13 samples)
- Delete: 7 gitignored `__pycache__/` directories

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `3_crewai/tests/` as the pytest target used in Task 6 verification.

- [ ] **Step 1: Delete stale `__pycache__` directories**

All 7 are gitignored (`.gitignore:3`), so this is untracked cleanup. Excludes `venv*/`.

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
find . -name __pycache__ -type d -not -path './venv*' -exec rm -rf {} +
find . -name __pycache__ -type d -not -path './venv*' | wc -l   # expect 0
```

- [ ] **Step 2: Rename both track folders**

```bash
git mv crewai_samples 3_crewai
git mv pydantic_ai_samples 4_pydantic_ai
```

- [ ] **Step 3: Verify each track still has its own config.py**

```bash
ls 3_crewai/config.py 4_pydantic_ai/config.py
```

Expected: both paths listed, no "No such file".

- [ ] **Step 4: Verify `learn_mcp/` and `learn_ahp/` were NOT touched**

```bash
ls -d learn_mcp learn_ahp
python -c "import learn_mcp; print('learn_mcp importable:', learn_mcp.__name__)"
```

Expected: both dirs exist at root; import succeeds. This guards the live MCP server.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: rename crewai_samples -> 3_crewai, pydantic_ai_samples -> 4_pydantic_ai

Both tracks already carry their own config.py, so no import changes.
learn_mcp/ and learn_ahp/ deliberately stay at root — they are
importable packages and module names cannot start with a digit."
```

---

### Task 3: Create `setup/` with the requirements files

**Files:**
- Create: `setup/README.md`
- Move: `requirements.txt`, `requirements-crewai.txt`, `requirements-pai.txt` → `setup/`

Note: `learn_mcp/requirements-mcp.txt` stays inside `learn_mcp/` — it belongs to that package and the spec leaves `learn_mcp/` untouched.

**Interfaces:**
- Produces: `setup/README.md`, linked from the rewritten `README.md` in Task 6.

- [ ] **Step 1: Move the three root requirements files**

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
mkdir -p setup
git mv requirements.txt requirements-crewai.txt requirements-pai.txt setup/
```

- [ ] **Step 2: Write `setup/README.md`**

Create `setup/README.md` with exactly this content:

```markdown
# Setup — environments per track

Three virtualenvs, because the tracks have irreconcilable dependency pins:
Pydantic AI 2.0 requires `google-genai>=2.0`, while the LangChain track's
`langchain-google-genai` pins `<2.0`.

| Track | venv | Requirements |
|---|---|---|
| `1_foundations/`, `2_langchain_langgraph/` | `venv/` | `setup/requirements.txt` |
| `3_crewai/` | `venv-crewai/` | `setup/requirements-crewai.txt` |
| `4_pydantic_ai/` | `venv-pai/` | `setup/requirements-pai.txt` |
| `learn_mcp/` | `venv/` | `learn_mcp/requirements-mcp.txt` |
| `learn_ahp/` | none — stdlib only | — |

## Install

```bash
python -m venv venv        && ./venv/bin/pip install -r setup/requirements.txt
python -m venv venv-crewai && ./venv-crewai/bin/pip install -r setup/requirements-crewai.txt
python -m venv venv-pai    && ./venv-pai/bin/pip install -r setup/requirements-pai.txt
```

All tracks share the single repo-root `.env` (see `.env.example`).

## Running samples

Each track holds its own `config.py`, so run samples **from inside the track
folder**:

```bash
cd 2_langchain_langgraph && python 04_agent_tools.py
```

`learn_mcp` is a package, so it runs from the repo root instead:

```bash
python -m learn_mcp.server
```

## Note on duplicated `config.py`

`1_foundations/config.py` and `2_langchain_langgraph/config.py` are identical
copies. This keeps every sample runnable with a bare `from config import ...`
and no `sys.path` shim. **A change to LLM setup must be applied to both.**
`3_crewai/config.py` and `4_pydantic_ai/config.py` are genuinely different
(different SDKs) and are not copies.
```

- [ ] **Step 3: Verify the files landed and nothing is left at root**

```bash
ls setup/
ls requirements*.txt 2>/dev/null | wc -l   # expect 0
```

Expected: 4 files in `setup/` (3 requirements + README.md); count `0` at root.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "refactor: move requirements files into setup/ with a README

Documents which venv pairs with which track and why config.py is
duplicated across the two LangChain tracks."
```

---

### Task 4: Rename `docs/` → `guides/` and move loose docs into it

**Files:**
- Move: `docs/` → `guides/`
- Move: `ARCHITECTURE.md`, `BLOG.md` → `guides/`
- Create: `guides/README.md`
- Modify: `.claude/settings.json` (one path string)

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `guides/superpowers/specs/` and `guides/superpowers/plans/` — the new spec/plan convention path, referenced by `guides/README.md`.

- [ ] **Step 1: Rename `docs/` and move the two loose markdown files into it**

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
git mv docs guides
git mv ARCHITECTURE.md BLOG.md guides/
```

- [ ] **Step 2: Verify the tree**

```bash
ls guides/
ls guides/superpowers/specs/ guides/interview-prep/ | head
ls docs 2>&1 | head -1     # expect "No such file or directory"
```

Expected: `guides/` contains `ARCHITECTURE.md`, `BLOG.md`, `blog-mcp-mental-models.md`, `interview-prep/`, `superpowers/`.

- [ ] **Step 3: Update the hardcoded `docs/superpowers` path in `.claude/settings.json`**

`.claude/settings.json:89` contains an absolute path that no longer exists. Replace the `docs/superpowers` segment with `guides/superpowers`:

```bash
python - <<'PY'
import pathlib
p = pathlib.Path(".claude/settings.json")
s = p.read_text()
before = s.count("llmapps/docs/superpowers")
s = s.replace("llmapps/docs/superpowers", "llmapps/guides/superpowers")
p.write_text(s)
print("replaced", before, "absolute path(s)")
PY
```

Expected: `replaced 1 absolute path(s)`.

Leave the *relative* `Bash(mkdir -p docs/superpowers/specs ...)` permission entries alone — they are historical allowlist records of commands already run, not live paths.

- [ ] **Step 4: Verify the JSON is still valid**

```bash
python -c "import json; json.load(open('.claude/settings.json')); print('settings.json valid')"
```

Expected: `settings.json valid`. If it raises, restore with `git checkout .claude/settings.json` and redo Step 3.

- [ ] **Step 5: Write `guides/README.md`**

Create `guides/README.md` with exactly this content:

```markdown
# Guides

Written material for this repo. Code lives in the numbered track folders.

| Path | Contents |
|---|---|
| `ARCHITECTURE.md` | How the tracks and shared config fit together |
| `BLOG.md` | Long-form writeup |
| `blog-mcp-mental-models.md` | MCP mental models post |
| `interview-prep/` | Interview revision pack (`00-INDEX.md` first) |
| `superpowers/specs/` | Design specs, `YYYY-MM-DD-<topic>-design.md` |
| `superpowers/plans/` | Implementation plans, `YYYY-MM-DD-<topic>.md` |

## Spec and plan path convention

This directory was renamed from `docs/` to `guides/` on 2026-08-17. Superpowers
skills default to writing specs to `docs/superpowers/specs/`, which would
recreate a bare `docs/` directory. **Specs and plans belong in
`guides/superpowers/`** — tell the skill that path explicitly, or move the file
after it is written.
```

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "refactor: rename docs/ -> guides/, move ARCHITECTURE.md and BLOG.md in

Adds guides/README.md documenting the new spec/plan path convention, and
updates the one absolute docs/superpowers path in .claude/settings.json."
```

---

### Task 5: Repair path references inside the guides

Nine references across 6 interview-prep files point at `crewai_samples/` or `pydantic_ai_samples/`. Three links in `04-mcp-ahp.md` also need their relative depth checked. `_merged.md` is a hand-maintained concatenation (no build script) so it is edited directly.

**Files:**
- Modify: `guides/interview-prep/00-INDEX.md` (2 refs, incl. structure block)
- Modify: `guides/interview-prep/01-cheatsheet.md` (1 ref)
- Modify: `guides/interview-prep/02-patterns.md` (1 ref)
- Modify: `guides/interview-prep/04-mcp-ahp.md` (1 moving ref + relative links)
- Modify: `guides/interview-prep/05-production.md` (3 refs)
- Modify: `guides/interview-prep/06-qa.md` (1 ref)
- Modify: `guides/interview-prep/_merged.md` (concatenation — same refs again)
- Modify: `guides/superpowers/specs/2026-08-17-repo-restructure-design.md` (only if it states its own old path)

- [ ] **Step 1: Rewrite the folder-name references**

`guides/superpowers/plans/` and `guides/superpowers/specs/` files dated before 2026-08-17 are excluded — they are historical records.

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
python - <<'PY'
import pathlib
targets = list(pathlib.Path("guides/interview-prep").glob("*.md"))
n = 0
for f in targets:
    s = orig = f.read_text()
    s = s.replace("crewai_samples/", "3_crewai/").replace("pydantic_ai_samples/", "4_pydantic_ai/")
    if s != orig:
        f.write_text(s); n += 1
        print("updated", f)
print(n, "file(s) updated")
PY
```

Expected: 7 files updated (`00`, `01`, `02`, `04`, `05`, `06`, `_merged`).

- [ ] **Step 2: Fix the relative-link depth in `04-mcp-ahp.md`**

Links from `guides/interview-prep/` to a repo-root folder need `../../`, which is
what they already use — `guides/` sits at the same depth `docs/` did, so **the
depth is unchanged**. Verify rather than edit:

```bash
grep -n "\.\./\.\./" guides/interview-prep/04-mcp-ahp.md
```

Expected: links to `../../learn_mcp/...`, `../../learn_ahp/...`, and now
`../../3_crewai/05_mcp_stock_analysis.py`. If any use `../` only, add the second level.

- [ ] **Step 3: Verify every rewritten path actually exists**

This catches a rename that pointed somewhere wrong.

```bash
python - <<'PY'
import pathlib, re
root = pathlib.Path(".")
bad = []
for f in pathlib.Path("guides/interview-prep").glob("*.md"):
    for m in re.finditer(r"\]\(((?:\.\./)+[^)]+)\)", f.read_text()):
        target = (f.parent / m.group(1)).resolve()
        if not target.exists():
            bad.append(f"{f}: {m.group(1)}")
for b in bad: print("BROKEN:", b)
print("broken links:", len(bad))
PY
```

Expected: `broken links: 0`.

- [ ] **Step 4: Confirm no stale folder names remain in the guides**

```bash
grep -rn "crewai_samples\|pydantic_ai_samples" guides/interview-prep/ | wc -l   # expect 0
grep -rln "crewai_samples\|pydantic_ai_samples" guides/superpowers/ | head       # historical, expected to remain
```

Expected: `0` for interview-prep. Hits under `guides/superpowers/` are the old plans/specs and are intentionally left alone.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "docs: update track paths in interview-prep guides

crewai_samples/ -> 3_crewai/, pydantic_ai_samples/ -> 4_pydantic_ai/.
Historical specs and plans keep their original paths as records."
```

---

### Task 6: Rewrite `README.md` and run full verification

The README is the entry point and carries the structure diagram plus run instructions. This task also runs the spec's whole verification checklist.

**Files:**
- Modify: `README.md` (structure block at ~lines 137-149, run commands at ~line 194, pip install at ~line 190, 4 folder refs)

- [ ] **Step 1: Replace the Project Structure block in `README.md`**

Find the fenced block under `## Project Structure` and replace its contents with:

```
├── 1_foundations/             # LLM basics: prompts, LCEL chains, memory (01–03)
│   ├── config.py              #   LLM clients, embeddings, retry + Langfuse
│   └── 01_basic_llm.py …      #   + _google.py variant of each
├── 2_langchain_langgraph/     # Agents, graphs, RAG, HITL (04–13)
│   ├── config.py              #   (copy — see setup/README.md)
│   ├── 04_agent_tools.py …    #   + _google.py variant of each
│   ├── studio_graphs.py       #   Clean graph exports for LangGraph Studio
│   └── langgraph.json         #   LangGraph Studio configuration
├── 3_crewai/                  # Role-based crews, MCP client, cost-aware loop
├── 4_pydantic_ai/             # Same 13 patterns, typed, single-file dual provider
├── learn_mcp/                 # MCP server: 10 tools, 5 resources, 4 prompts
├── learn_ahp/                 # Agent Host Protocol simulation (stdlib only)
├── guides/                    # Docs: architecture, interview prep, specs, plans
├── setup/                     # requirements*.txt + environment guide
├── newrelic.ini               # New Relic agent config (gitignored)
├── .env                       # API tokens (gitignored)
├── .env.example               # Template for required env vars
└── .claude/skills/            # Claude Code skills (Langfuse, etc.)
```

- [ ] **Step 2: Add a navigation table directly under `## Project Structure`**

Insert after the closing fence of the structure block:

```markdown
### Where to start

| Track | Run from | Teaches |
|---|---|---|
| `1_foundations/` | `cd 1_foundations` | Prompt templates, LCEL, chat memory |
| `2_langchain_langgraph/` | `cd 2_langchain_langgraph` | Tools, routing, RAG, HITL, fan-out, cycles |
| `3_crewai/` | `cd 3_crewai` | Role-based crews, MCP consumption, cost routing |
| `4_pydantic_ai/` | `cd 4_pydantic_ai` | The same patterns, typed and testable |
| `learn_mcp/` | repo root | Writing an MCP server (tools/resources/prompts) |
| `learn_ahp/` | repo root | Multi-client session state above the agent |

Each track has its own `config.py` and virtualenv — see [setup/README.md](setup/README.md).
```

- [ ] **Step 3: Fix the run and install commands**

Samples now run from inside their track. Update the two commands:

- `python 04_agent_tools.py` → `cd 2_langchain_langgraph && python 04_agent_tools.py`
- `pip install -r requirements.txt` → `pip install -r setup/requirements.txt`

Also update the sample tables so `01`–`03` are labelled `1_foundations/` and `04`–`13` are labelled `2_langchain_langgraph/`.

```bash
grep -n "python 04_agent_tools.py\|requirements.txt" README.md
```

Use the output to locate every occurrence, then edit each.

- [ ] **Step 4: Verify no stale paths remain in `README.md`**

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
grep -n "crewai_samples\|pydantic_ai_samples\|docs/" README.md | wc -l   # expect 0
grep -n "^requirements.txt\|(requirements.txt)\| requirements.txt" README.md   # expect only setup/ paths
```

Expected: `0` stale folder refs.

- [ ] **Step 5: Verify every markdown link in `README.md` resolves**

```bash
python - <<'PY'
import pathlib, re
s = pathlib.Path("README.md").read_text()
bad = [m.group(1) for m in re.finditer(r"\]\(([^)#:]+\.(?:md|py|txt|ini|json))\)", s)
       if not pathlib.Path(m.group(1)).exists()]
for b in bad: print("BROKEN:", b)
print("broken links:", len(bad))
PY
```

Expected: `broken links: 0`.

- [ ] **Step 6: Run the full spec verification checklist**

```bash
BASE=$(cat /tmp/llmapps-restructure-base)   # recorded before Task 1

# a) git recorded renames, not delete+add
git log --oneline "$BASE"..HEAD
git diff --stat "$BASE" HEAD -- . | tail -3

# b) imports resolve inside each track (no code was edited)
REPO=$(pwd)
(cd 1_foundations       && "$REPO"/venv/bin/python        -c "import config; print('1_foundations OK')")
(cd 2_langchain_langgraph && "$REPO"/venv/bin/python      -c "import config; print('2_langchain_langgraph OK')")
(cd 3_crewai            && "$REPO"/venv-crewai/bin/python -c "import config; print('3_crewai OK')")
(cd 4_pydantic_ai       && "$REPO"/venv-pai/bin/python    -c "import config; print('4_pydantic_ai OK')")

# c) the live MCP server still starts from repo root
./venv/bin/python -c "import learn_mcp.server; print('learn_mcp.server imports OK')"

# d) tests still pass
./venv-crewai/bin/python -m pytest 3_crewai/tests -q
./venv/bin/python -m pytest learn_mcp/tests -q

# e) no sample .py file was modified across the whole restructure
git diff --numstat "$BASE" HEAD -- '*.py' | awk '$1!=0 || $2!=0' | grep -vc "=>" || echo 0
```

Expected: (b) four OK lines; (c) OK; (d) both suites pass; (e) `0` — every `.py`
line in the diff should be a rename (`=>`), never a content change.

If (e) is non-zero, a sample was edited — that violates a Global Constraint. Report it.

- [ ] **Step 7: Verify `langgraph.json` still resolves its graphs**

```bash
cd 2_langchain_langgraph && ../venv/bin/python -c "
import json; cfg = json.load(open('langgraph.json'))
import pathlib
for name, ref in cfg['graphs'].items():
    p = pathlib.Path(ref.split(':')[0])
    assert p.exists(), f'{name} -> missing {p}'
print(len(cfg['graphs']), 'graph targets resolve')
" && cd ..
```

Expected: `6 graph targets resolve`.

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "docs: rewrite README for numbered track structure

New structure diagram, a where-to-start navigation table, and run
commands updated to run samples from inside their track folder."
```

---

### Task 7: Final sweep for stale references

A catch-all pass over anything the earlier tasks missed.

**Files:** any file surfaced by the sweep.

- [ ] **Step 1: Sweep the whole repo for stale paths**

```bash
cd /Users/ashishsingh/Documents/CodeWorkSpace/llmapps
grep -rn "crewai_samples\|pydantic_ai_samples" \
  --include="*.md" --include="*.py" --include="*.json" --include="*.txt" --include="*.ini" . \
  2>/dev/null | grep -v "^./venv" | grep -v "guides/superpowers/"
```

Expected: no output. Hits under `guides/superpowers/` are historical and excluded by design.

- [ ] **Step 2: Confirm the root is clean**

```bash
ls -F | grep -v "/$"
```

Expected files only: `.env.example`, `.gitignore`, `README.md`, `newrelic.ini`.
No loose `.py` files, no `requirements*.txt`, no `ARCHITECTURE.md`/`BLOG.md`.

- [ ] **Step 3: Confirm the final directory listing matches the spec**

```bash
ls -d */ | grep -v venv
```

Expected exactly: `1_foundations/`, `2_langchain_langgraph/`, `3_crewai/`,
`4_pydantic_ai/`, `guides/`, `learn_ahp/`, `learn_mcp/`, `setup/`.

- [ ] **Step 4: Commit any fixes**

```bash
git status --short
# if anything changed:
git add -A && git commit -m "docs: fix remaining stale path references"
```

If Step 1–3 were all clean, there is nothing to commit — say so and finish.

---

## Rollback

Every task is a self-contained commit of moves plus doc edits. Record the
pre-restructure commit before starting Task 1:

```bash
git rev-parse HEAD > /tmp/llmapps-restructure-base
```

To undo the whole restructure:

```bash
git revert --no-commit $(cat /tmp/llmapps-restructure-base)..HEAD \
  && git commit -m "revert: repo restructure"
```

If that file is gone, find the base with `git log --oneline` — it is the commit
immediately before `refactor: split LangChain samples...`.

Nothing outside the repo is mutated except `.claude/settings.json` (one path
string, tracked in git). `~/.claude.json`, the three venvs, and `learn_mcp/`
are never touched.

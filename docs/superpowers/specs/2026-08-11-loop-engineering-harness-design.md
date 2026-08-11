# Loop Engineering Harness (`learn_loop/`) — Design

> A from-scratch, staged-teaching project: an LLM writes Python that must pass
> real hidden pytest suites. The loop owns iteration and policy; the verifier is
> free, objective code. Built to teach loop engineering, not to re-skin
> `crewai_samples/07_market_digest.py`.

## Goal

Build a loop harness where the **policy is the product**: an escalation ladder,
no-progress detection, and explicit stop reasons — all pure functions with real
unit tests that run with no network and no LLM.

The user implements the core functions at each stage against a supplied
signature, docstring, and failing test (TDD). Claude writes the scaffolding.

Success = one command runs 6 fixtures and prints a table the user can fully
explain, including *how much the unsolvable task cost*.

## Why not just extend sample 07

`07_market_digest.py` is a working loop, but as a *learning* vehicle it has two
limits this project fixes:

1. **The loop lives inside CrewAI's `guardrail_max_retries`.** The framework owns
   iteration, so there is no visible attempt history, no ability to change
   strategy between attempts, and no convergence analysis.
2. **Its gate can only check internal consistency** (is price inside the forecast
   band, is the rationale short enough). It cannot check whether the call was
   *right*. Code-with-hidden-tests gives ground truth instead.

## Decisions (locked)

| # | Decision | Rationale |
|---|---|---|
| 1 | Domain = Python code verified by hidden pytest | Ground-truth gate, free and objective |
| 2 | Execution = subprocess containment (option A) | Teaches AST allowlisting; no Docker dependency; `Sandbox` protocol allows Docker later |
| 3 | Leverage = feedback **+ escalation ladder** (option B) | Makes policy an explicit, testable object; where the economics live |
| 4 | Tasks = 6 hand-written fixtures with **hidden** tests | Hidden tests prevent `if n == 5: return 120` special-casing |
| 5 | LLM **sees the function signature**, never the tests | Failures are about behavior, not name-guessing |
| 6 | Scope = runnable + measurable (option A) | Analysis write-up is a follow-up, not this build |
| 7 | `generate` and `sandbox` are **injected** into `run_task()` | The single choice that makes the loop unit-testable |
| 8 | No LLM reflection step | Unverifiable; pytest output already carries the information objectively |
| 9 | `is_stuck` **jumps** the ladder rather than retrying | Converts a wasted iteration into a strategy change |
| 10 | Budget checked **before** each call | Checking after allows overspending by one (expensive) call |

## Non-goals (YAGNI)

No web UI. No Docker implementation (protocol only). No persistence or resume.
No public-benchmark import (HumanEval etc.). No multi-file code generation —
one function per task. No concurrency across tasks; sequential keeps cost legible
and logs readable. No LLM-based reflection.

## Environment

Runs in the existing repo `venv`. Dependencies are `pytest` and `httpx`, both
already installed. Reuses the repo-root `.env` and the NERD_COMPLETION proxy via
a thin local config mirroring `crewai_samples/config.py`. No new virtualenv.

## Architecture

```
                    ┌──────────────────────────────────────────┐
   Task fixture ───▶│              run_task()                  │
   (prompt +        │   the loop — owns iteration & policy      │
    hidden tests)   └───┬──────────────┬──────────────┬─────────┘
                        │              │              │
                   ┌────▼────┐   ┌─────▼─────┐  ┌─────▼──────┐
                   │ Generator│   │  Verifier │  │   Policy   │
                   │ (LLM)   │   │  (pytest) │  │  (pure)    │
                   └─────────┘   └───────────┘  └────────────┘
                     injected      injected       pure fns
                     callable      Sandbox        next_rung()
                                   protocol       is_stuck()
                                                  should_stop()
```

### Modules

| Module | Responsibility | Network | Unit-testable |
|---|---|---|---|
| `config.py` | NERD proxy LLM factory + `/models` pricing lookup | yes | no |
| `tasks.py` | `Task` dataclass; load fixtures from disk | no | yes |
| `safety.py` | AST scan — reject dangerous constructs before execution | no | **yes** |
| `sandbox.py` | `Sandbox` protocol + `SubprocessSandbox`; parse pytest | subprocess | yes |
| `policy.py` | Escalation ladder, no-progress detection, stop conditions | no | **yes** |
| `loop.py` | `run_task()` — orchestration | no | **yes (fakes)** |
| `ledger.py` | Immutable cost/outcome accounting | no | yes |
| `run.py` | CLI: wires real LLM + real sandbox, prints tables | yes | no |

### Per-attempt data flow

```
prompt + signature + (feedback from prior attempt)
  │
  ▼  generate(rung, messages) -> code            [injected]
  ▼  safety.scan(code) -> list[str]              [pure, no execution]
       rejected? -> defects ARE the feedback; no subprocess spawned
  ▼  sandbox.run(code, task) -> SandboxResult    [subprocess, timeout]
  ▼  policy: accept | retry rung | escalate | stop
```

### Directory layout

```
learn_loop/
├── README.md
├── config.py           # thin NERD proxy wiring (mirrors crewai_samples/config.py)
├── tasks.py
├── safety.py
├── sandbox.py
├── policy.py
├── loop.py
├── ledger.py
├── run.py
├── tasks/              # 6 fixture dirs: prompt.md, test_solution.py, meta.json
└── tests/              # unit tests — no network, no LLM
```

## The policy

### Escalation ladder

| Rung | Model | Context given | Rationale |
|---|---|---|---|
| 0 | `gpt-5-mini` | prompt + signature only | Most tasks are easy; pay nothing extra to find out |
| 1 | `gpt-5-mini` | + failing test names & assertion messages | Cheap model, now told what broke |
| 2 | `gpt-5-mini` | + full traceback + its own previous code | Maximum context, still cheap |
| 3 | `gpt-5` | full context, **fresh conversation** | Capability escalation; fresh start avoids anchoring |

Rung 3 resets the conversation deliberately: after three failures the transcript
is mostly wrong reasoning, and models anchor on their own prior attempts.

### Pure functions (user implements these)

```python
def next_rung(current: int, history: list[Attempt]) -> int | None:
    """Which rung to try next. None means give up."""

def is_stuck(history: list[Attempt]) -> bool:
    """True when the last two attempts failed identically — same failing
    tests, same error signature. Asking again unchanged is money for nothing."""

def should_stop(history, ledger, limits) -> StopReason | None:
    """SOLVED | MAX_ATTEMPTS | BUDGET_EXCEEDED | UNSAFE_REPEATED | STUCK_AT_TOP"""
```

### Stop reasons

Five distinct reasons, because "it stopped" is not diagnosable:

- `SOLVED` — all tests pass. The only success.
- `MAX_ATTEMPTS` — iteration cap hit (default 6).
- `BUDGET_EXCEEDED` — cost ceiling hit; checked **before** each call using the
  prior attempt's token count as the estimate. Imprecise by design; documented.
- `UNSAFE_REPEATED` — AST scanner rejected twice; the model isn't taking the hint.
- `STUCK_AT_TOP` — stuck on the top rung with nowhere to escalate. The honest
  failure; what fixture 6 must produce.

### Attempt record

```python
@dataclass(frozen=True)
class Attempt:
    rung: int
    model: str
    code: str
    safety_defects: tuple[str, ...]    # non-empty => never executed
    result: SandboxResult | None        # None if safety rejected
    cost_usd: float
    duration_s: float
```

Frozen dataclasses; history is an immutable tuple that grows — same style as
`CostTracker`/`Ledger` in samples 06 and 07. The full decision history stays
inspectable, which is what makes the summary table possible.

## The verifier — two gates, cheap first

### Gate 1: `safety.scan(code)` — pure AST, no execution

```python
BANNED_MODULES = {"os", "sys", "subprocess", "socket", "shutil",
                  "pathlib", "urllib", "requests", "importlib", "ctypes"}
BANNED_CALLS   = {"eval", "exec", "compile", "__import__", "open", "input"}
BANNED_ATTRS   = {"__globals__", "__builtins__", "__subclasses__", "__code__"}
```

Returns readable defect strings. Non-empty means no subprocess is spawned and the
defects become the next attempt's feedback — a dangerous attempt costs zero
execution and still teaches the loop something.

`__subclasses__` is listed because `().__class__.__base__.__subclasses__()` is
the classic escape route.

**Stated honestly in the README:** this is a denylist, weaker than a true
allowlist, and it is *containment for a non-adversarial generator* — not a
security boundary.

### Gate 2: `SubprocessSandbox.run(code, task)`

```python
class Sandbox(Protocol):
    def run(self, code: str, task: Task) -> SandboxResult: ...
```

Implementation:

1. `tempfile.TemporaryDirectory()` — fresh dir per attempt, auto-cleaned
2. Write `solution.py`; copy the hidden `test_solution.py` in
3. `subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "--tb=short"],
   cwd=tmp, timeout=10, capture_output=True)`
4. Parse to `SandboxResult(passed, total, failed_tests, stdout_tail, timed_out,
   duration_s)`

`-I` is isolated mode — ignores `PYTHONPATH` and user site-packages, so generated
code cannot import whatever happens to be installed. `cwd=tmp` keeps relative
writes in the throwaway dir. `timeout=10` guards infinite loops, and
`timed_out=True` is a **distinct** signal: "your code hangs" is different
feedback from "assertion failed".

Pytest output is parsed from the short-form summary lines rather than adding a
`pytest-json-report` dependency. Format is stable across versions; revisit if flaky.

## Fixtures

Each fixture is a directory: `prompt.md`, `test_solution.py` (never shown to the
LLM), `meta.json` (carries `entry_point`, `difficulty`, `expected_outcome`).

| # | Task | Difficulty | What it proves |
|---|---|---|---|
| 1 | `sum_list` — sum a list of ints | trivial | Loop terminates on rung 0, ~1 call, near-zero cost |
| 2 | `parse_duration` — `"1h30m"` → seconds | moderate | Under-specified edges (empty, bare `"45s"`, invalid) — feedback earns its keep |
| 3 | `merge_intervals` — merge overlapping ranges | moderate | Off-by-one on touching intervals `[1,2],[2,3]` |
| 4 | `roman_to_int` — with validation | moderate | Must *reject* invalid input, not just parse valid |
| 5 | `lru_cache_decorator` — bounded LRU, eviction order | hard | Stateful + ordering; expected to force rung 3 |
| 6 | `sort_stably_in_constant_space` | **impossible** | Contradictory spec → must yield `STUCK_AT_TOP` cleanly |

Fixture 6 carries `"expected_outcome": "unsolvable"`, so the summary reports
"gave up correctly" as a **pass of the harness**. Its job is to spend a bounded
amount and stop, not to succeed.

`meta.json.entry_point` lets the sandbox assert the function exists before running
tests, giving a clean "you didn't define `X`" message.

## Staged teaching plan

At each stage Claude writes the scaffolding **and a failing unit test**; the user
implements until it passes. Function signatures and docstrings are always
supplied — the user implements behavior against a spec, never guesses an interface.

| Stage | Claude writes | User writes | Test passes when |
|---|---|---|---|
| 1 | `tasks.py`, all 6 fixtures, `tests/test_safety.py` | **`safety.scan()`** | Dangerous imports/calls/attrs detected; clean code passes; defects readable |
| 2 | `sandbox.py`, `SandboxResult`, `tests/test_policy.py` | **`is_stuck()`, `next_rung()`, `should_stop()`** | Identical-failure detection; ladder advances; all 5 stop reasons fire |
| 3 | `ledger.py`, fakes, `tests/test_loop.py` | **`run_task()`** | Solves on rung 0 with a good fake; escalates with a stubborn fake; stops on the impossible fake |
| 4 | `run.py`, real LLM wiring, tables | *(together)* run live | User can explain every number in the output |

Stage 3 is the payoff: the loop is verified entirely by fakes — no API key, no
subprocess, milliseconds.

If the user is stuck at any stage, Claude walks through it or supplies the
implementation on request.

## Output of `run.py`

```
TASK               OUTCOME        RUNG  ATTEMPTS  COST      TIME
sum_list           SOLVED            0         1  $0.00021   1.2s
parse_duration     SOLVED            1         2  $0.00068   3.4s
merge_intervals    SOLVED            0         1  $0.00034   1.8s
roman_to_int       SOLVED            2         3  $0.00120   5.1s
lru_cache          SOLVED            3         4  $0.01340   9.7s
stable_constant    STUCK_AT_TOP      3         6  $0.02100  22.3s   (expected)

Solve rate            5/5 solvable  (100%)
Correct give-ups      1/1 impossible
Cost per solved task  $0.00317
Rung distribution     r0: 2   r1: 1   r2: 1   r3: 1
Spent on the failure  $0.021  (40% of total)
```

(Illustrative numbers — actual values come from the run.)

The last line is the lesson most write-ups omit: **failures cost the most**,
because they exhaust every rung.

## Testing

```bash
python -m pytest learn_loop/tests -q     # no network, no LLM
```

Sandbox tests spawn real subprocesses (fast, hermetic) and verify the timeout
path with a deliberate `while True`. Plain pytest with fakes, following the
existing convention in `crewai_samples/tests/`.

## Risks

| Risk | Mitigation |
|---|---|
| Rung 3 never triggers because `gpt-5-mini` solves everything, leaving the ladder unexercised | Fixture 5 is tuned to be genuinely hard. If it still solves on rung 0, add a harder fixture rather than claim the ladder was tested. |
| Cost numbers are estimates, not bills | Priced from the gateway `/models` endpoint like sample 06; surface `cached_prompt_tokens` where available and label the assumption. |
| Pytest summary parsing breaks on a version bump | Format is stable; if flaky, add `pytest-json-report`. |
| Budget pre-check can stop just short of the limit | Documented as deliberate; the alternative overspends by one expensive call. |
| Denylist AST scan is not a security boundary | Stated plainly in README; generator is non-adversarial; `Sandbox` protocol allows a Docker implementation later. |

## Build phases

1. **Stage 1** — `tasks.py`, 6 fixtures, `safety.py` (user), `tests/test_safety.py`
2. **Stage 2** — `sandbox.py`, `policy.py` (user), `tests/test_policy.py`
3. **Stage 3** — `ledger.py`, `loop.py` (user), `tests/test_loop.py` with fakes
4. **Stage 4** — `config.py`, `run.py`, live run, read the numbers together

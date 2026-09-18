# Setup — which venv for which track

Three virtualenvs, because CrewAI, Pydantic AI, and LangChain pin conflicting
dependency versions. Installing them together resolves to a broken set, so each
track gets its own environment.

| Venv          | Requirements                | Serves |
| ------------- | --------------------------- | ------ |
| `venv`        | `requirements.txt`          | [`1_langchain/`](../1_langchain/), [`4_llamaindex/`](../4_llamaindex/), [`learn_mcp/`](../learn_mcp/), [`learn_ahp/`](../learn_ahp/) |
| `venv-crewai` | `requirements-crewai.txt`   | [`2_crewai/`](../2_crewai/) |
| `venv-pai`    | `requirements-pai.txt`      | [`3_pydantic_ai/`](../3_pydantic_ai/) |

All three live at the repo root and are gitignored.

## Why `4_llamaindex/` shares `venv`

`2_crewai/` and `3_pydantic_ai/` need isolation because they pin conflicting
versions of shared dependencies. LlamaIndex does not: installing it alongside
the LangChain pins was verified purely additive — `openai`, `pydantic`, `httpx`
and `langchain-core` all keep the versions LangChain wants.

**The risk this accepts:** a future `llama-index` bump could pull `openai` or
`pydantic` somewhere LangChain dislikes, breaking *two* tracks at once instead
of one. If that happens, split it out into `venv-llama` with its own
requirements file rather than downgrading either track.

One pin in `requirements.txt` is load-bearing:
`llama-index-workflows==2.19.1`. On 2.24.0, `4_llamaindex/06_agentic_rag.py`
raises `TypeError: unhashable type: 'FunctionAgent'`. Don't unpin it.

## Install

```bash
# LangChain / LangGraph + the MCP and AHP packages
python3 -m venv venv && source venv/bin/activate
pip install -r setup/requirements.txt
pip install -r learn_mcp/requirements-mcp.txt      # only if using learn_mcp/
deactivate

# CrewAI
python3 -m venv venv-crewai && source venv-crewai/bin/activate
pip install -r setup/requirements-crewai.txt
deactivate

# Pydantic AI
python3 -m venv venv-pai && source venv-pai/bin/activate
pip install -r setup/requirements-pai.txt
deactivate
```

## Credentials

One `.env` at the repo root serves every track:

```bash
cp .env.example .env
```

At minimum set `NERD_COMPLETION_API_TOKEN` and `NERD_COMPLETION_BASE_URL`.
Langfuse, New Relic, and Finnhub keys are optional — the samples degrade to
no-ops without them. See [`.env.example`](../.env.example) for the full list.

Every track's `config.py` loads that root `.env` by an explicit relative path,
so samples work from whatever directory you run them in.

## Running samples

Run from inside the track, so `from config import ...` resolves:

```bash
source venv/bin/activate
cd 1_langchain && python 01_basic_llm.py
```

With New Relic — `newrelic.ini` stays at the repo root, so point one level up:

```bash
cd 1_langchain
NEW_RELIC_CONFIG_FILE=../newrelic.ini newrelic-admin run-program python 01_basic_llm.py
```

`learn_mcp/` and `learn_ahp/` are packages, not scripts. Run them as modules
**from the repo root**:

```bash
python -m learn_mcp.server
python -m learn_ahp.demo
```

## Tests

```bash
source venv-crewai/bin/activate && pytest 2_crewai/tests
source venv/bin/activate        && pytest learn_mcp/tests
```

## Note on per-track `config.py`

Each track carries its own `config.py`. These are **not** copies to keep in
sync — they wrap different SDKs and have diverged accordingly (roughly 270, 70,
and 400 lines). A change to LLM setup in one track does not imply a matching
change in the others.

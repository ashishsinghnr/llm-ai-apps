# LlamaIndex Track — `4_llamaindex/`

**Date:** 2026-09-18
**Status:** Approved, pending implementation

## Problem

The repo teaches RAG six times — `1_langchain/08_rag.py`, `10_agentic_rag.py`,
their `_google` twins, and the two `3_pydantic_ai/` equivalents — and all six
stop before the hard part. Every one of them indexes the *same five hardcoded
strings* and splits them by character count (`chunk_size=300`).

That is the right call for teaching the concept, but it means the repo has no
coverage of what actually dominates real RAG work: getting messy source material
into good chunks. There is no file loading, no structure-aware splitting, no
persistence, and no way to see why chunking strategy matters.

## Goal

Add a fourth track that fills that gap, playing to LlamaIndex's specific
strength (ingestion + retrieval) rather than re-teaching patterns the other
tracks already cover well.

Non-goals:

- Mirroring all 13 patterns. LlamaIndex is not a general agent framework;
  samples 05/11/12/13 would be redundant or awkward versions of what
  `1_langchain/` and `3_pydantic_ai/` already do better.
- Replacing or editing the existing RAG samples. They stay as the
  "assemble-it-by-hand" reference.
- A persistent vector DB (Chroma/pgvector). `SimpleVectorStore` on disk is
  enough to teach embed-once-query-many.

## Verified constraints

Everything below was checked against the live environment, not assumed.

### The NERD proxy works with LlamaIndex

`/embeddings` returns 200 with 1536-dim vectors; `/chat/completions` returns
200. LlamaIndex's `OpenAI` and `OpenAIEmbedding` both accept `api_base` +
`api_key`, the same shape `1_langchain/config.py` already passes to
`ChatOpenAI`. An end-to-end `VectorStoreIndex` → `as_query_engine()` → `query()`
round trip succeeded through the proxy.

### No TLS override needed

`OpenAIEmbedding` reaches the proxy with a default client — no `verify=False`,
no custom `http_client`. This matters: the samples must not teach disabling TLS
verification. `learn_mcp/certs.py` already handles corporate-proxy CA bundles
via `SSL_CERT_FILE` for anyone who needs it.

### Shares the existing `venv`

A `pip install --dry-run` resolved `llama-index-core`,
`llama-index-llms-openai`, `llama-index-embeddings-openai` and
`llama-index-readers-file` as **29 purely additive packages** — nothing
downgraded. Confirmed after a real install: `openai 2.44.0`, `pydantic 2.12.5`,
`httpx 0.28.1` and `langchain-core 1.2.11` were all left untouched.

So this track reuses `venv` and `setup/requirements.txt`, unlike `2_crewai/` and
`3_pydantic_ai/`, which need isolation for genuine conflicts.

**Accepted risk:** a future `llama-index` bump could pull `openai` or `pydantic`
in a direction LangChain dislikes, breaking two tracks at once. Recorded in
`setup/README.md`; the fix if it happens is to split out `venv-llama` then.

### `llama-index-workflows` must be pinned `==2.19.1`

`FunctionAgent` (sample 06) is **broken on `llama-index-workflows` 2.24.0**, the
version `llama-index-core 0.14.24` pulls by default. `workflows` stores the
agent in a `WeakKeyDictionary` serializer cache, but `FunctionAgent` is a
Pydantic model with `eq=True` and therefore unhashable:

```text
File workflows/runtime/types/plugin.py, in _compose_serializer
    cached = self._serializer_cache.get(workflow)
TypeError: unhashable type: 'FunctionAgent'
```

Confirmed a genuine library incompatibility, not a usage error — it reproduces
with correct `await agent.run(...)` inside an event loop. `2.19.1` works.
`setup/requirements.txt` pins it with a comment explaining why, so nobody
"helpfully" unpins it.

Related gotcha for sample 06: `agent.run()` must be awaited inside an async
function. Wrapping it as `asyncio.run(agent.run(...))` raises
`RuntimeError: no running event loop`.

### `Settings` is a global, not a factory

LlamaIndex configures models through a module-level `Settings` singleton rather
than the `get_openai_llm()` factory functions the other tracks use. The track's
`config.py` therefore *sets* `Settings.llm` / `Settings.embed_model` on import
rather than returning clients. This is an idiom difference worth teaching
explicitly, not papering over.

## Target structure

```text
4_llamaindex/
├── README.md               # track overview + what differs from 1_langchain
├── config.py               # loads root .env, sets Settings, OTLP tracing
├── 01_quickstart.py        # VectorStoreIndex in ~5 lines vs 90 in 1_langchain
├── 02_ingest_real_docs.py  # SimpleDirectoryReader over ../guides/
├── 03_chunking.py          # markdown vs sentence-window vs semantic splitting
├── 04_persist.py           # persist() / load_index_from_storage()
├── 05_query_engines.py     # top-k, response synthesis modes, source citation
├── 06_agentic_rag.py       # QueryEngineTool + FunctionAgent
└── storage/                # gitignored — generated index artifacts
```

## The samples

### 01 — Quickstart: the abstraction contrast

Indexes the **same five strings** as `1_langchain/08_rag.py`, deliberately, so
the comparison is exact. `1_langchain/08_rag.py` spends ~90 lines assembling
splitter → embeddings → store → retriever → prompt → chain by hand.
LlamaIndex collapses it to:

```python
index = VectorStoreIndex.from_documents(docs)
answer = index.as_query_engine().query(question)
```

Teaches what the abstraction buys (speed) and costs (the pipeline stages are now
invisible). Points back at `1_langchain/08_rag.py` for the version where every
stage is explicit.

### 02 — Ingesting real documents

`SimpleDirectoryReader("../guides", recursive=True, required_exts=[".md"])` over
the repo's own docs. Answers questions about this project. Shows `Document`
metadata (`file_name`, `file_path`), why metadata matters for citation, and how
to exclude generated artifacts (`_merged.md`).

### 03 — Chunking strategy, the core sample

The gap-filling sample. Runs the **same query** through four splitters over the
same real markdown and prints the retrieved chunks side by side:

| Splitter | Splits on |
| -------- | --------- |
| `SentenceSplitter` | token count — the LangChain-equivalent baseline |
| `MarkdownNodeParser` | heading structure, so sections stay intact |
| `SentenceWindowNodeParser` | one sentence, retrieved with a surrounding window |
| `SemanticSplitterNodeParser` | embedding-similarity drops, i.e. topic boundaries |

The point is that chunking is a *decision with visible consequences*, not the
fixed `chunk_size=300` constant it appears to be in the other tracks.

### 04 — Persistence

`index.storage_context.persist("./storage")` then
`load_index_from_storage()`. Prints wall-clock and embedding-call counts for
cold build vs warm load, making the embed-once-query-many split concrete.
`storage/` is gitignored.

### 05 — Query engines

`similarity_top_k`, response modes (`compact`, `refine`, `tree_summarize`),
and `response.source_nodes` with scores for citation. Shows how the same
retrieved context yields different answers depending on synthesis strategy.

### 06 — Agentic RAG

`QueryEngineTool` wrapped in a `FunctionAgent`, so the agent decides whether to
search. Direct counterpart to `1_langchain/10_agentic_rag.py` and
`3_pydantic_ai/10_agentic_rag.py` — same pattern, third framework.

## Integration

- **Numbering:** `4_llamaindex/` slots after `3_pydantic_ai/`. Depth 1, so the
  `parent.parent` constraint from the restructure is respected.
- **`.env`:** `config.py` loads the root `.env` by explicit relative path, the
  pattern `3_pydantic_ai/config.py` established and the restructure applied to
  `1_langchain/config.py`.
- **Requirements:** four `llama-index-*` pins appended to
  `setup/requirements.txt` (shared venv), with a comment naming the track.
- **Observability:** traces go to **both Langfuse and New Relic** over OTLP,
  following `3_pydantic_ai/config.py` rather than `1_langchain/`'s `newrelic`
  agent. LlamaIndex has no native New Relic integration, and the `newrelic`
  agent has no LlamaIndex instrumentation — it would produce transaction traces
  with no LLM or retrieval detail. The OpenInference instrumentor emits OTel
  spans; one BatchSpanProcessor per backend ships the same spans to each.
  New Relic's OTLP host is derived from `NEW_RELIC_HOST` (the agent collector
  hostname is *not* the OTLP ingest host), overridable via
  `NEW_RELIC_OTLP_ENDPOINT`. `config.check_observability()` sends one real span
  per backend to verify. Verified live: both returned `✓ OK`.
- **Docs:** new row in the README track table; `setup/README.md` gains a note
  that this track shares `venv`, plus the coupling risk; `guides/README.md`
  lists this spec.
- **`.gitignore`:** `4_llamaindex/storage/`.

## Verification

- `cd 4_llamaindex && python 01_quickstart.py` … through `06_agentic_rag.py`,
  each producing a grounded answer
- `02` retrieves real content from `../guides/`
- `03` shows visibly different chunk boundaries across the four splitters
- `04` warm load performs zero embedding calls
- `06` answers a general-knowledge question *without* retrieving, and a
  repo-specific one *with* retrieval
- Existing tracks unaffected: `pytest learn_mcp/tests 2_crewai/tests` still
  passes, and `1_langchain/01_basic_llm.py` still runs on the shared venv

# 4_llamaindex — Ingestion & Retrieval

The other three tracks teach the 13 agent patterns. This one goes deep on the
step they all skip: **getting real documents into an index well.**

Every RAG sample elsewhere in this repo — `1_langchain/08_rag.py`,
`3_pydantic_ai/08_rag.py` and their variants — indexes the same five hardcoded
strings split by character count. That teaches the concept and stops exactly
where production RAG begins. These six samples pick it up from there, indexing
the repo's own [`guides/`](../guides/) folder.

## Samples

| # | File | What it teaches |
| - | ---- | --------------- |
| 01 | `01_quickstart.py` | The abstraction contrast — the same 5 docs as `1_langchain/08_rag.py` in 2 lines instead of ~90 |
| 02 | `02_ingest_real_docs.py` | `SimpleDirectoryReader`, document metadata, why citation needs it, filtering generated files |
| 03 | `03_chunking.py` | **The core sample.** Four splitters over the same corpus, side by side |
| 04 | `04_persist.py` | `persist()` / `load_index_from_storage()` — 45x faster, 0 embedding calls |
| 05 | `05_query_engines.py` | `similarity_top_k`, score cutoffs, and the three synthesis modes |
| 06 | `06_agentic_rag.py` | `QueryEngineTool` + `FunctionAgent` — the agent decides whether to search |

Run them in order, from inside this directory:

```bash
source ../venv/bin/activate
cd 4_llamaindex
python 01_quickstart.py
```

## What makes this track different

**It shares `venv` with `1_langchain/`.** Unlike `2_crewai/` and
`3_pydantic_ai/`, LlamaIndex resolves cleanly against the LangChain pins —
verified additive, nothing downgraded. Requirements live in
[`setup/requirements.txt`](../setup/requirements.txt).

**`Settings` is a global, not a factory.** The other tracks' `config.py` returns
clients (`get_openai_llm()`). LlamaIndex reads a module-level singleton:

```python
Settings.llm = OpenAI(...)                       # set once
index = VectorStoreIndex.from_documents(docs)    # implicitly uses it
```

So `config.setup()` here mutates global state instead of returning anything.
The consequence: you cannot easily run two differently-configured models
side by side, which is why this track is OpenAI-only where
`3_pydantic_ai/` runs both providers per sample.

**It indexes real files.** Samples 02-06 read `../guides/`, so the answers are
about this actual repository. Change a doc and the answers change.

## Observability

Traces go to **Langfuse and New Relic**, both over OTLP, like
[`3_pydantic_ai/`](../3_pydantic_ai/) — not via the `newrelic` Python agent that
[`1_langchain/`](../1_langchain/) uses. Two reasons:

- LlamaIndex has no native New Relic integration
- the `newrelic` agent has no LlamaIndex instrumentation, so it would report
  transaction traces with no LLM or retrieval detail inside them

Instead the OpenInference instrumentor emits OpenTelemetry spans and one
exporter per backend ships the same spans to each. New Relic ingests OTLP
natively. Each backend is skipped when its credentials are missing, so samples
run untraced without complaint.

The New Relic OTLP host is derived from `NEW_RELIC_HOST` — note that the agent
collector hostname is *not* the OTLP ingest host:

| `NEW_RELIC_HOST` | OTLP endpoint used |
| ---------------- | ------------------ |
| `staging-collector.*` | `https://staging-otlp.nr-data.net/v1/traces` |
| EU region | `https://otlp.eu01.nr-data.net/v1/traces` |
| anything else (US prod) | `https://otlp.nr-data.net/v1/traces` |

Override with `NEW_RELIC_OTLP_ENDPOINT`. To confirm data is really landing:

```bash
python -c "import config; config.setup(); config.check_observability()"
```

It sends one real span to each backend and prints what accepted it — the live
sample runs deliberately silence per-batch export errors to keep output clean.

## The chunking sample, in one table

Sample 03's output over the same 20 markdown files:

| Splitter | Nodes | Median chars | Parse | Best score |
| -------- | ----- | ------------ | ----- | ---------- |
| `SentenceSplitter` (baseline) | 171 | 1605 | 0.17s | 0.560 |
| `MarkdownNodeParser` | 245 | 713 | 0.02s | 0.633 |
| `SentenceWindowNodeParser` | 1520 | 94 | 0.08s | 0.681 |
| `SemanticSplitterNodeParser` | 20* | 1978 | 11.46s | 0.567 |

\* on a 6-document subset — it embeds every sentence to find boundaries, so it
is ~200x slower to parse than the alternatives.

Same corpus, same query, retrieval units differing by 17x in size. That shape is
what decides whether an answer survives the split — which is the argument for
treating `chunk_size` as a design decision rather than a default.

## Gotchas worth knowing

**`llama-index-workflows` is pinned to 2.19.1.** On 2.24.0, sample 06 dies with
`TypeError: unhashable type: 'FunctionAgent'` inside the workflows serializer
cache. Don't unpin it; see the comment in `setup/requirements.txt`.

**`FunctionAgent.run()` is async-only.** It must be awaited inside a running
loop — `asyncio.run(agent.run(...))` raises `RuntimeError: no running event
loop`. Sample 06 wraps everything in `async def main()`.

**`storage/` is gitignored.** Sample 04 generates it; delete it freely.

## Design spec

[`guides/superpowers/specs/2026-09-18-llamaindex-track-design.md`](../guides/superpowers/specs/2026-09-18-llamaindex-track-design.md)
records why the track is scoped to ingestion rather than mirroring all 13
patterns, and every environment constraint verified before it was built.

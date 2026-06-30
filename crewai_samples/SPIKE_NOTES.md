# CrewAI Spike Notes — Task 1 Findings

## Resolved versions (pinned in requirements-crewai.txt)

| Package       | Version |
|---------------|---------|
| crewai        | 1.15.1  |
| crewai-tools  | 1.15.1  |
| pytest        | 9.1.1   |
| python-dotenv | 1.2.2   |

## Venv isolation

CrewAI must live in its own `venv-crewai/` — it pulls chromadb, lancedb, litellm, and
openai>=2.30 which conflict with the repo's existing `langchain==1.2.x` stack in `venv/`.

## Proxy chat completion (Step 3)

**Result: PROXY_OK**

```python
llm = LLM(
    model="openai/gpt-5",
    base_url=os.environ["NERD_COMPLETION_BASE_URL"],
    api_key=os.environ["NERD_COMPLETION_API_TOKEN"],
    # NOTE: do NOT pass temperature=0 — gpt-5 only accepts the default (1).
    # Passing temperature=0 causes a 400 error from the proxy.
)
llm.call("Reply with exactly: PROXY_OK")  # returns "PROXY_OK"
```

**Key finding:** `temperature=0` is rejected by the proxy with HTTP 400
(`"temperature" does not support 0.0 with this model. Only the default (1) value is
supported`). All downstream examples must omit `temperature` or leave it at the default.

## Proxy embedder (Step 4)

**Result: PROXY_OK — embedder routes through proxy correctly**

The answer `Poseidonis` was retrieved from knowledge, proving embeddings went through
the proxy without an auth error.

**Critical finding: use `api_base`, NOT `base_url`**

The `openai` embedder provider spec uses `api_base` (not `base_url`) to override the
endpoint. Using `base_url` silently falls back to `api.openai.com`, causing a 401.

```python
embedder = {
    "provider": "openai",
    "config": {
        "model": "text-embedding-3-small",
        "api_key": os.environ["NERD_COMPLETION_API_TOKEN"],
        "api_base": os.environ["NERD_COMPLETION_BASE_URL"],  # <-- api_base, not base_url
    },
}
```

This is the confirmed embedder dict shape for `get_crew_embedder()` in Task 2.

## Sentence-transformer fallback

NOT needed — the proxy embedder path works. For offline/airgapped environments, the
fallback is:

```python
embedder = {"provider": "sentence-transformer", "config": {"model": "all-MiniLM-L6-v2"}}
```
(requires `pip install sentence-transformers` separately, not in requirements-crewai.txt)

## Notable console noise / deprecation warnings

- CrewAI prints tracing preference messages on first run ("Tracing has been disabled /
  Tracing is disabled"). Not a warning — informational only. Suppress with
  `CREWAI_TRACING_ENABLED=false` in `.env`.
- `[CrewAIEventsBus] Warning: Ending event 'llm_call_failed' emitted with empty scope
  stack` — only appears on a failed LLM call, not on success. Not a concern.
- No Python deprecation warnings from crewai or its dependencies at import time.

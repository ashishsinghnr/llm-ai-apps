"""CrewAI sample track — shared configuration (NERD_COMPLETION proxy).

CrewAI routes LLM calls through LiteLLM. For an OpenAI-compatible proxy the
model name MUST be prefixed `openai/`, the LLM kwarg is `base_url` (not
api_base), and api_key is required even if the proxy is keyless.

gpt-5 is the verified default and routes through CrewAI 1.15.1's native
OpenAI path (the name is sent `openai/`-prefixed to the proxy base_url).
Non-OpenAI models (e.g. `gemini/...`) fall back to LiteLLM and require
`pip install litellm` plus proxy support for that model.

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

    gpt-5 is the verified default: the `openai/` prefix routes through
    CrewAI 1.15.1's native OpenAI SDK path (no LiteLLM needed). Non-OpenAI
    providers (e.g. `gemini/...`) route via LiteLLM and require
    `pip install litellm` plus proxy support for that model.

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

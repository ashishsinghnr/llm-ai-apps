"""
Shared Configuration — Pydantic AI Sample Track
=================================================
The Pydantic AI counterpart to the repo-root ``config.py`` (which is
LangChain-specific).  It centralizes three things so each sample file can stay
focused on the *pattern* it teaches:

  1. Model factories that point Pydantic AI at the NERD_COMPLETION proxy.
  2. A ``run_both_providers`` helper — every sample runs the SAME example
     against OpenAI **and** Google back-to-back and prints both outputs.
  3. Observability — Logfire + Langfuse + New Relic, all via OpenTelemetry,
     configured once per process and no-op safe when keys are missing.

Why two providers are wired differently (proven by a Phase-0 spike):
  • OpenAI (gpt-5) speaks the proxy's OpenAI-compatible endpoint directly, so
    we use ``OpenAIChatModel`` + ``OpenAIProvider(base_url=...)`` (Route A).
  • Gemini is NOT bridged onto the OpenAI schema by the proxy (it 503s with a
    ``'contents'`` error), so we reach it on the Google-native path with a
    ``genai.Client`` configured exactly like the LangChain config
    (``api_version="v1"`` + Authorization header), handed to
    ``GoogleProvider(client=...)`` (Route B).

Usage:
    from config import get_model, run_both_providers, setup_observability, flush_observability

    setup_observability()                       # call once at startup
    def demo(model, label):                     # sync sample
        agent = Agent(model, instructions="...")
        print(agent.run_sync("hello").output)
    run_both_providers(demo)                    # runs for OpenAI, then Google
    flush_observability()                       # flush traces before exit

    # Async samples (streaming, graphs) just declare `async def demo(...)`:
    async def demo(model, label):
        async with agent.run_stream("hi") as r: ...
    run_both_providers(demo)                     # coroutine is auto-run
"""

import asyncio
import base64
import inspect
import json
import os

import httpx
from dotenv import load_dotenv

# The .env lives at the repo root (one level up from this file).  Load it
# explicitly so samples work regardless of the current working directory.
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# ── Environment ───────────────────────────────────────────────────────
NERD_API_TOKEN = os.environ.get("NERD_COMPLETION_API_TOKEN")
NERD_BASE_URL = os.environ.get("NERD_COMPLETION_BASE_URL")

OPENAI_MODEL = os.environ.get("PAI_OPENAI_MODEL", "gpt-5")
GOOGLE_MODEL = os.environ.get("PAI_GOOGLE_MODEL", "gemini-2.5-flash")

# Provider keys, default model, and a pretty label for the run banner.
PROVIDERS = ("openai", "google")
PROVIDER_LABELS = {
    "openai": f"OpenAI · {OPENAI_MODEL}",
    "google": f"Google · {GOOGLE_MODEL}",
}


# ── Model factories ───────────────────────────────────────────────────

def get_openai_model(model: str | None = None):
    """OpenAI via the proxy's OpenAI-compatible endpoint (Route A)."""
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(
        model or OPENAI_MODEL,
        provider=OpenAIProvider(base_url=NERD_BASE_URL, api_key=NERD_API_TOKEN),
    )


def _strip_function_ids(obj) -> bool:
    """Recursively drop the ``id`` field from functionCall/functionResponse parts.

    google-genai 2.x adds an ``id`` to function-call parts (for parallel tool
    calling), but the proxy's Gemini ``v1`` endpoint rejects the unknown field
    with a 400. We remove it from the outgoing request so multi-turn tool
    calling works.  Returns True if anything was stripped.
    """
    changed = False
    if isinstance(obj, dict):
        for key in ("functionCall", "functionResponse", "function_call", "function_response"):
            part = obj.get(key)
            if isinstance(part, dict) and part.pop("id", None) is not None:
                changed = True
        for value in obj.values():
            changed = _strip_function_ids(value) or changed
    elif isinstance(obj, list):
        for item in obj:
            changed = _strip_function_ids(item) or changed
    return changed


class _StripFunctionIdTransport(httpx.AsyncBaseTransport):
    """httpx transport that scrubs function-call ``id`` from Gemini requests."""

    def __init__(self):
        self._inner = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request):
        body = await request.aread()
        if body:
            try:
                data = json.loads(body)
            except ValueError:
                data = None
            if data is not None and _strip_function_ids(data):
                new_body = json.dumps(data).encode("utf-8")
                headers = [
                    (k, v) for k, v in request.headers.raw if k.lower() != b"content-length"
                ]
                request = httpx.Request(
                    request.method, request.url,
                    headers=headers, content=new_body, extensions=request.extensions,
                )
        return await self._inner.handle_async_request(request)

    async def aclose(self):
        await self._inner.aclose()


def get_google_model(model: str | None = None):
    """Gemini via the proxy's Google-native endpoint (Route B).

    The proxy's google-genai route needs ``api_version="v1"`` (the SDK
    defaults to v1beta, which 404s) and the token echoed as an
    ``Authorization`` header — identical to the LangChain ``config.py``.  We
    also inject a custom transport to strip the function-call ``id`` field that
    the v1 endpoint rejects (see ``_strip_function_ids``), so tool-calling
    samples work on Gemini too.
    """
    from google import genai
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    client = genai.Client(
        api_key=NERD_API_TOKEN,
        http_options={
            "base_url": NERD_BASE_URL,
            "api_version": "v1",
            "headers": {"Authorization": NERD_API_TOKEN},
            "async_client_args": {"transport": _StripFunctionIdTransport()},
        },
    )
    return GoogleModel(model or GOOGLE_MODEL, provider=GoogleProvider(client=client))


def get_model(provider: str):
    """Return a Pydantic AI model for ``provider`` in {"openai", "google"}."""
    if provider == "openai":
        return get_openai_model()
    if provider == "google":
        return get_google_model()
    raise ValueError(f"Unknown provider {provider!r}; expected one of {PROVIDERS}")


# ── Embeddings (OpenAI via the proxy) ─────────────────────────────────
# Pydantic AI has no embeddings abstraction, so the RAG samples (08, 10) call
# the OpenAI SDK directly through the proxy.  Embeddings are independent of the
# chat provider — both provider runs retrieve with the same OpenAI vectors.

def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """Embed a list of strings via the proxy's OpenAI-compatible endpoint."""
    from openai import OpenAI

    client = OpenAI(base_url=NERD_BASE_URL, api_key=NERD_API_TOKEN)
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


# ── Run-on-both-providers helper ──────────────────────────────────────

def run_both_providers(fn, *, providers: tuple[str, ...] = PROVIDERS):
    """Call ``fn(model, label)`` once per provider with a banner.

    ``fn`` may be sync or ``async`` — a returned coroutine is run with
    ``asyncio.run``.  Errors from one provider are caught and printed so the
    other provider still runs (the proxy occasionally 503s).
    """
    for key in providers:
        label = PROVIDER_LABELS[key]
        print("\n" + "=" * 70)
        print(f"  ▶ {label}")
        print("=" * 70)
        try:
            model = get_model(key)
            result = fn(model, label)
            if inspect.iscoroutine(result):
                asyncio.run(result)
        except Exception as e:  # noqa: BLE001 — keep the other provider alive
            print(f"  [skipped {label}: {type(e).__name__}: {str(e).splitlines()[0][:160]}]")


# ── Observability — Logfire + Langfuse + New Relic via OpenTelemetry ──
# Pydantic AI emits OpenTelemetry spans through Logfire.  We configure Logfire
# once and fan those spans out to any backend whose keys are present:
#   • Logfire cloud  — only if LOGFIRE_TOKEN is set (else send_to_logfire=False)
#   • Langfuse       — OTLP export to its /api/public/otel endpoint (Basic auth)
#   • New Relic      — OTLP export to its OTLP endpoint (api-key header)
# Each backend is independent and best-effort: a missing key disables just that
# backend, and export failures never interrupt a sample run.

LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY")
LANGFUSE_BASE_URL = (
    os.environ.get("LANGFUSE_BASE_URL")
    or os.environ.get("LANGFUSE_HOST")
    or "https://cloud.langfuse.com"
)

NEW_RELIC_LICENSE_KEY = os.environ.get("NEW_RELIC_LICENSE_KEY")
NEW_RELIC_HOST = os.environ.get("NEW_RELIC_HOST", "")


def _default_nr_otlp_endpoint() -> str:
    """Pick New Relic's OTLP endpoint from NEW_RELIC_HOST / key region.

    NOTE: ``NEW_RELIC_HOST`` (e.g. ``staging-collector.newrelic.com``) is the
    APM-*agent* collector and does NOT accept OTLP. The matching OTLP/HTTP
    ingest host is derived here instead:
      • staging  → https://staging-otlp.nr-data.net/v1/traces
      • EU        → https://otlp.eu01.nr-data.net/v1/traces
      • US prod   → https://otlp.nr-data.net/v1/traces
    """
    host = NEW_RELIC_HOST.lower()
    key = (NEW_RELIC_LICENSE_KEY or "").lower()
    if "staging" in host:
        return "https://staging-otlp.nr-data.net/v1/traces"
    if "eu" in host or key.startswith("eu"):
        return "https://otlp.eu01.nr-data.net/v1/traces"
    return "https://otlp.nr-data.net/v1/traces"


# Explicit override wins; otherwise auto-detect from NEW_RELIC_HOST.
NEW_RELIC_OTLP_ENDPOINT = os.environ.get("NEW_RELIC_OTLP_ENDPOINT") or _default_nr_otlp_endpoint()

LOGFIRE_TOKEN = os.environ.get("LOGFIRE_TOKEN")

_OBSERVABILITY_READY = False  # configure-once guard


def _otlp_backends() -> list[tuple[str, str, dict[str, str]]]:
    """Single source of truth: (name, endpoint, headers) for each OTLP backend
    whose keys are present.  Used for both live export and the probe."""
    backends = []

    # Langfuse — OTLP/HTTP with Basic auth (public:secret, base64).
    if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
        token = base64.b64encode(
            f"{LANGFUSE_PUBLIC_KEY}:{LANGFUSE_SECRET_KEY}".encode()
        ).decode()
        endpoint = LANGFUSE_BASE_URL.rstrip("/") + "/api/public/otel/v1/traces"
        backends.append(("Langfuse", endpoint, {"Authorization": f"Basic {token}"}))

    # New Relic — OTLP/HTTP with api-key header.
    if NEW_RELIC_LICENSE_KEY:
        backends.append(("New Relic", NEW_RELIC_OTLP_ENDPOINT, {"api-key": NEW_RELIC_LICENSE_KEY}))

    return backends


def _build_span_processors() -> list:
    """Build a BatchSpanProcessor → OTLP exporter for each configured backend."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    processors = []
    for name, endpoint, headers in _otlp_backends():
        try:
            processors.append(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, headers=headers)))
        except Exception as e:  # noqa: BLE001
            print(f"  [{name} exporter init failed: {type(e).__name__}: {e}]")
    return processors


def _enabled_backends() -> list[str]:
    """Names of the observability backends that have keys configured."""
    backends = ["Logfire"] if LOGFIRE_TOKEN else []
    backends.extend(name for name, _, _ in _otlp_backends())
    return backends


def check_observability(timeout: int = 15) -> dict[str, bool]:
    """Send one real test span to each OTLP backend and report what actually
    works (Logfire/Langfuse/New Relic). Use this to confirm data is landing —
    the live sample runs silence per-batch export errors to keep output clean.
    """
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    # Capture one real ReadableSpan to re-export to each backend.
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    with provider.get_tracer("observability-check").start_as_current_span("observability-check") as span:
        span.set_attribute("purpose", "connectivity-check")
    captured = memory.get_finished_spans()

    results: dict[str, bool] = {}
    for name, endpoint, headers in _otlp_backends():
        try:
            exporter = OTLPSpanExporter(endpoint=endpoint, headers=headers, timeout=timeout)
            ok = exporter.export(captured) == SpanExportResult.SUCCESS
        except Exception:  # noqa: BLE001
            ok = False
        results[name] = ok
        print(f"  [check] {name:10} {endpoint}  ->  {'✓ OK' if ok else '✗ FAILED'}")
    return results


def setup_observability(service_name: str = "pydantic-ai-samples") -> None:
    """Configure Logfire + OTel fan-out once.  Safe to call repeatedly."""
    global _OBSERVABILITY_READY
    if _OBSERVABILITY_READY:
        return
    _OBSERVABILITY_READY = True

    # Capture full prompt/completion (and tool-call) content on GenAI spans —
    # OpenTelemetry's `gen_ai` semantic-convention switch. This is what makes the
    # traces useful for prompt-level debugging AND for evals (a judge needs to see
    # the output). Set via setdefault so an explicit env value always wins.
    # ⚠️ Content may include secrets/PII. Set the env var to "false" in any
    # environment with real user data, or add a redaction processor upstream.
    os.environ.setdefault("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")

    try:
        import logfire
    except ImportError:
        print("  [observability disabled — logfire not installed]")
        return

    # Tracing is best-effort: silence the OTLP exporter's retry/failure chatter
    # so a flaky backend (or a corporate TLS proxy) never floods sample stdout.
    import logging

    for _name in (
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.sdk.trace.export",
        "opentelemetry.exporter.otlp",
    ):
        logging.getLogger(_name).setLevel(logging.CRITICAL)

    try:
        logfire.configure(
            service_name=service_name,
            # Send to Logfire cloud only when a token is configured.
            send_to_logfire="if-token-present",
            console=False,  # keep sample stdout clean
            additional_span_processors=_build_span_processors() or None,
        )
        logfire.instrument_pydantic_ai()  # trace every Agent run/tool/model call
        logfire.instrument_openai()       # also trace the underlying OpenAI SDK calls
        backends = _enabled_backends()
        print(f"  [observability: {', '.join(backends) if backends else 'none (no keys set)'}]")
    except Exception as e:  # noqa: BLE001 — never let tracing break a sample
        print(f"  [observability disabled — configure failed: {type(e).__name__}: {e}]")


def flush_observability() -> None:
    """Flush buffered spans before the process exits."""
    try:
        import logfire

        logfire.force_flush()
    except Exception:  # noqa: BLE001
        pass


# ── Retry helper (parity with the LangChain track) ────────────────────
# Pydantic AI handles most retries internally (Agent(retries=...) and
# ModelRetry).  This thin wrapper covers transient proxy/network errors that
# surface as exceptions from a whole run, so samples don't die on a flaky 503.

def with_retry(fn, *, max_retries: int = 3, delay: int = 20):
    """Run ``fn()`` with simple back-off on transient errors; return its value."""
    import time

    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            wait = delay * (attempt + 1)
            print(f"  [{type(e).__name__} — retry {attempt + 1}/{max_retries} in {wait}s]")
            time.sleep(wait)
    print("  [max retries reached — skipping]")
    return None

"""
Shared Configuration — LlamaIndex Sample Track
================================================
The LlamaIndex counterpart to ``1_langchain/config.py``.  It exists to
centralize three things so each sample stays focused on the *pattern* it
teaches.

The big idiom difference from the other tracks
----------------------------------------------
``1_langchain/config.py`` and ``3_pydantic_ai/config.py`` export **factories** —
you call ``get_openai_llm()`` and get a client back.  LlamaIndex instead uses a
module-level **global**, ``Settings``, that every index, splitter, and query
engine reads implicitly:

    Settings.llm = OpenAI(...)             # set once
    index = VectorStoreIndex.from_documents(docs)   # picks up Settings.llm

So ``setup()`` here *mutates global state* rather than returning anything.  That
is idiomatic LlamaIndex, and worth noticing: it means you cannot easily run two
differently-configured models side by side the way ``run_both_providers`` does
in the Pydantic AI track.  This track is OpenAI-only for that reason.

Observability
-------------
Traces go to Langfuse **and** New Relic, both over OTLP. LlamaIndex has no
native New Relic integration and the `newrelic` agent has no LlamaIndex
instrumentation, so this track uses the OpenTelemetry route that
``3_pydantic_ai/config.py`` established: OpenInference emits the spans, and one
exporter per backend ships the same spans to each. Either backend is skipped
when its credentials are absent.

    python -c "import config; config.setup(); config.check_observability()"

confirms what is actually accepting data.

Usage:
    from config import setup, GUIDES_DIR, flush_observability

    setup()                       # configure Settings.llm + embeddings + tracing
    ...                           # build indexes, run queries
    flush_observability()         # flush traces before exit
"""

import base64
import os
import warnings

from dotenv import load_dotenv

# The .env lives at the repo root (one level up from this file).  Load it
# explicitly so samples work regardless of the current working directory.
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# ── Environment ───────────────────────────────────────────────────────
NERD_API_TOKEN = os.environ.get("NERD_COMPLETION_API_TOKEN")
NERD_BASE_URL = os.environ.get("NERD_COMPLETION_BASE_URL")

LLM_MODEL = os.environ.get("LI_OPENAI_MODEL", "gpt-5")
EMBED_MODEL = os.environ.get("LI_EMBED_MODEL", "text-embedding-3-small")

# Samples 02-06 index the repo's own documentation.  Resolved relative to this
# file so it works from any working directory.
GUIDES_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "guides"))

# Generated-artifact filenames to skip when ingesting guides/ — a merged copy of
# other files would double-count every chunk in it.
SKIP_FILES = ("_merged.md",)

# ── Observability endpoints ───────────────────────────────────────────
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY")
LANGFUSE_BASE_URL = os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")

NEW_RELIC_LICENSE_KEY = os.environ.get("NEW_RELIC_LICENSE_KEY")
NEW_RELIC_HOST = os.environ.get("NEW_RELIC_HOST", "")

_TRACING_READY = False


# ── Model + embedding setup ───────────────────────────────────────────

def setup(*, quiet: bool = False) -> None:
    """Point LlamaIndex's global ``Settings`` at the NERD_COMPLETION proxy.

    Both the LLM and the embedding model speak the proxy's OpenAI-compatible
    endpoints, so a plain ``api_base`` + ``api_key`` is all it takes — the same
    shape ``1_langchain/config.py`` passes to ``ChatOpenAI``.

    No TLS override is needed.  If you are behind a TLS-inspecting corporate
    proxy and see SSLCertVerificationError, point ``SSL_CERT_FILE`` at your CA
    bundle (``learn_mcp/certs.py`` builds one) rather than disabling verify.
    """
    if not NERD_API_TOKEN or not NERD_BASE_URL:
        raise SystemExit(
            "NERD_COMPLETION_API_TOKEN / NERD_COMPLETION_BASE_URL are not set.\n"
            "Copy .env.example to .env at the repo root and fill them in."
        )

    from llama_index.core import Settings
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI

    Settings.llm = OpenAI(
        model=LLM_MODEL,
        api_key=NERD_API_TOKEN,
        api_base=NERD_BASE_URL,
    )
    Settings.embed_model = OpenAIEmbedding(
        model=EMBED_MODEL,
        api_key=NERD_API_TOKEN,
        api_base=NERD_BASE_URL,
    )

    _setup_observability(quiet=quiet)

    if not quiet:
        print(f"  Settings.llm         = {LLM_MODEL} (via NERD proxy)")
        print(f"  Settings.embed_model = {EMBED_MODEL}")


# ── Observability (Langfuse + New Relic, both over OTLP) ──────────────
#
# LlamaIndex has no native New Relic integration, and the `newrelic` Python
# agent (which 1_langchain/ uses) has no LlamaIndex instrumentation — it would
# give transaction traces with no LLM or retrieval detail inside them.
#
# So this track takes the same route as 3_pydantic_ai/: the OpenInference
# instrumentor emits OpenTelemetry spans, and one BatchSpanProcessor per
# backend ships the SAME spans to both places. New Relic ingests OTLP natively.

def _default_nr_otlp_endpoint() -> str:
    """Pick New Relic's OTLP trace endpoint from NEW_RELIC_HOST.

    NOTE: ``NEW_RELIC_HOST`` (e.g. ``staging-collector.newrelic.com``) is the
    *agent* collector, which is NOT the OTLP ingest host. The mapping:
      • staging → https://staging-otlp.nr-data.net/v1/traces
      • EU      → https://otlp.eu01.nr-data.net/v1/traces
      • US prod → https://otlp.nr-data.net/v1/traces
    """
    host = NEW_RELIC_HOST.lower()
    if host.startswith("staging"):
        return "https://staging-otlp.nr-data.net/v1/traces"
    if host.startswith("collector.eu") or (NEW_RELIC_LICENSE_KEY or "").startswith("eu"):
        return "https://otlp.eu01.nr-data.net/v1/traces"
    return "https://otlp.nr-data.net/v1/traces"


NEW_RELIC_OTLP_ENDPOINT = (
    os.environ.get("NEW_RELIC_OTLP_ENDPOINT") or _default_nr_otlp_endpoint()
)


def _otlp_backends() -> list[tuple[str, str, dict[str, str]]]:
    """(name, endpoint, headers) for each backend whose credentials are present."""
    backends: list[tuple[str, str, dict[str, str]]] = []

    # Langfuse — OTLP/HTTP with Basic auth (public:secret, base64).
    if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
        token = base64.b64encode(
            f"{LANGFUSE_PUBLIC_KEY}:{LANGFUSE_SECRET_KEY}".encode()
        ).decode()
        backends.append((
            "Langfuse",
            LANGFUSE_BASE_URL.rstrip("/") + "/api/public/otel/v1/traces",
            {"Authorization": f"Basic {token}"},
        ))

    # New Relic — OTLP/HTTP with the license key in an api-key header.
    if NEW_RELIC_LICENSE_KEY:
        backends.append((
            "New Relic",
            NEW_RELIC_OTLP_ENDPOINT,
            {"api-key": NEW_RELIC_LICENSE_KEY},
        ))

    return backends


def _setup_observability(*, quiet: bool = False) -> None:
    """Instrument LlamaIndex and export its spans to every configured backend.

    Missing credentials or a missing package is a no-op — samples still run,
    just untraced.
    """
    global _TRACING_READY
    if _TRACING_READY:
        return

    backends = _otlp_backends()
    if not backends:
        return

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

            # service.name is what New Relic groups the entity by.
            provider = TracerProvider(
                resource=Resource.create({
                    "service.name": os.environ.get(
                        "NEW_RELIC_APP_NAME", "llamaindex-samples"
                    ),
                })
            )

            attached = []
            for name, endpoint, headers in backends:
                try:
                    provider.add_span_processor(
                        BatchSpanProcessor(
                            OTLPSpanExporter(endpoint=endpoint, headers=headers)
                        )
                    )
                    attached.append(name)
                except Exception as exc:  # noqa: BLE001
                    if not quiet:
                        print(f"  {name}: exporter init failed ({type(exc).__name__})")

            if not attached:
                return

            trace.set_tracer_provider(provider)
            LlamaIndexInstrumentor().instrument(tracer_provider=provider)

            _TRACING_READY = True
            if not quiet:
                print(f"  tracing → {', '.join(attached)}")
    except ImportError as exc:
        # openinference-instrumentation-llama-index or the OTel SDK is missing
        if not quiet:
            print(f"  tracing disabled (missing package: {exc.name})")
    except Exception as exc:  # noqa: BLE001 - tracing must never break a sample
        if not quiet:
            print(f"  tracing setup failed ({type(exc).__name__}) — continuing untraced")


def flush_observability() -> None:
    """Flush buffered spans to every backend. Call before script exit.

    Spans are batched asynchronously, so a short-lived script can exit before
    they are sent.
    """
    if not _TRACING_READY:
        return
    try:
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        if hasattr(provider, "force_flush"):
            provider.force_flush()
    except Exception:  # noqa: BLE001 - never fail a sample on flush
        pass


def check_observability(timeout: int = 15) -> dict[str, bool]:
    """Send one real span to each backend and report what actually accepted it.

    The live sample runs silence per-batch export errors to keep output clean,
    so use this when you need to confirm data is really landing.

        python -c "import config; config.setup(); config.check_observability()"
    """
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    memory = InMemorySpanExporter()
    probe = TracerProvider()
    probe.add_span_processor(SimpleSpanProcessor(memory))
    with probe.get_tracer("observability-check").start_as_current_span(
        "observability-check"
    ) as span:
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


# ── Shared helpers ────────────────────────────────────────────────────

def load_guides(*, limit: int | None = None):
    """Load the repo's own markdown docs from ``guides/`` as LlamaIndex Documents.

    Skips generated artifacts (see ``SKIP_FILES``) so merged copies do not
    double-count chunks.
    """
    from llama_index.core import SimpleDirectoryReader

    docs = SimpleDirectoryReader(
        GUIDES_DIR,
        recursive=True,
        required_exts=[".md"],
    ).load_data()

    docs = [d for d in docs if d.metadata.get("file_name") not in SKIP_FILES]
    return docs[:limit] if limit else docs


def banner(title: str) -> None:
    """Print a section header in the same style as the other tracks."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

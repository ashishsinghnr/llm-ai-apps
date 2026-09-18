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

Usage:
    from config import setup, GUIDES_DIR, flush_observability

    setup()                       # configure Settings.llm + embeddings + tracing
    ...                           # build indexes, run queries
    flush_observability()         # flush traces before exit
"""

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


# ── Observability (Langfuse via OpenTelemetry) ────────────────────────

def _setup_observability(*, quiet: bool = False) -> None:
    """Attach the OpenInference LlamaIndex instrumentor, if Langfuse is set up.

    Langfuse 4.x is OpenTelemetry-based: rather than a LlamaIndex-specific
    callback, it consumes OTel spans emitted by the OpenInference instrumentor.
    Missing keys or a missing package is a no-op — samples still run, just
    without traces.
    """
    global _TRACING_READY
    if _TRACING_READY:
        return

    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from langfuse import get_client
            from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

            client = get_client()
            if not client.auth_check():
                if not quiet:
                    print("  Langfuse: credentials rejected — tracing disabled")
                return

            LlamaIndexInstrumentor().instrument()
            _TRACING_READY = True
            if not quiet:
                print("  Langfuse: tracing enabled")
    except ImportError:
        # openinference-instrumentation-llama-index not installed
        return
    except Exception as exc:  # noqa: BLE001 - tracing must never break a sample
        if not quiet:
            print(f"  Langfuse: setup failed ({type(exc).__name__}) — continuing untraced")


def flush_observability() -> None:
    """Flush buffered Langfuse spans. Call before script exit.

    Spans are batched asynchronously, so a short-lived script can exit before
    they are sent.
    """
    if not _TRACING_READY:
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:  # noqa: BLE001 - never fail a sample on flush
        pass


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

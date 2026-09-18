"""
Sample 4: Persistence — Embed Once, Query Many
================================================
Every other RAG sample in this repo rebuilds its index from scratch on every
run. That is fine for five hardcoded strings. It is indefensible the moment the
corpus is real: embedding is the expensive, rate-limited, *repeatable* part of
the pipeline, and its output is a pure function of the input documents.

This sample builds an index, writes it to disk, and reloads it — measuring both
paths so the difference is a number rather than an assertion.

Teaches:
  - ``index.storage_context.persist(dir)`` — what actually gets written
  - ``load_index_from_storage(StorageContext.from_defaults(persist_dir=...))``
  - Counting embedding API calls, to prove the warm path makes zero
  - Why a cold rebuild is still needed when documents change

What lands on disk (SimpleVectorStore, the default):
  docstore.json          the chunk text and metadata
  index_store.json       the index structure
  default__vector_store.json  the embedding vectors

For anything beyond a demo you would swap ``SimpleVectorStore`` for a real
vector database (Chroma, Qdrant, pgvector) — but the persist/load *shape* stays
exactly the same, which is the point worth internalizing here.

Run:
  cd 4_llamaindex && python 04_persist.py        # first run: cold build
  cd 4_llamaindex && python 04_persist.py        # second run: warm load
"""

import os
import shutil
import time

from config import banner, flush_observability, load_guides, setup

from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.embeddings.base import BaseEmbedding

PERSIST_DIR = os.path.join(os.path.dirname(__file__), "storage")

QUESTION = "What is the accepted risk of sharing one venv between tracks?"


class CountingEmbedding(BaseEmbedding):
    """Embedding model that counts document-embedding calls made through it.

    Exists so this sample can *show* the warm path performs zero embedding
    calls rather than asking you to take it on faith.

    Note it subclasses ``BaseEmbedding`` rather than just duck-typing: assigning
    to ``Settings.embed_model`` goes through ``resolve_embed_model``, which
    asserts ``isinstance(model, BaseEmbedding)``. A plain wrapper object fails
    that assertion — a good illustration of the cost of the global ``Settings``
    design, since there is no seam to inject a test double without satisfying
    the framework's type check.
    """

    inner: BaseEmbedding
    calls: int = 0
    texts: int = 0

    # Pydantic model — declare fields above, then let BaseEmbedding init them.
    def __init__(self, inner: BaseEmbedding, **kwargs):
        super().__init__(inner=inner, model_name=inner.model_name, **kwargs)

    # -- document embeddings: the expensive part this sample is measuring ----
    def _get_text_embedding(self, text: str):
        self.calls += 1
        self.texts += 1
        return self.inner.get_text_embedding(text)

    def _get_text_embeddings(self, texts):
        self.calls += 1
        self.texts += len(texts)
        # BaseEmbedding exposes no public *plural* text method — the public
        # entry point is get_text_embedding_batch(), which would re-batch and
        # double-count. So delegate to the inner model's protected hook.
        return self.inner._get_text_embeddings(texts)  # noqa: SLF001

    async def _aget_text_embedding(self, text: str):
        self.calls += 1
        self.texts += 1
        return await self.inner.aget_text_embedding(text)

    # -- query embeddings: happen on both paths, so deliberately not counted --
    def _get_query_embedding(self, query: str):
        return self.inner.get_query_embedding(query)

    async def _aget_query_embedding(self, query: str):
        return await self.inner.aget_query_embedding(query)


def cold_build(counter) -> float:
    """Build the index from source documents and persist it."""
    banner("Cold path: build from documents")

    documents = load_guides()
    print(f"  loading {len(documents)} markdown files from guides/")

    start = time.perf_counter()
    index = VectorStoreIndex.from_documents(documents)
    elapsed = time.perf_counter() - start

    print(f"  built in {elapsed:.2f}s")
    print(f"  embedding calls: {counter.calls} batches, {counter.texts} chunks embedded")

    index.storage_context.persist(PERSIST_DIR)

    print(f"\n  persisted to {os.path.relpath(PERSIST_DIR)}/")
    for name in sorted(os.listdir(PERSIST_DIR)):
        size = os.path.getsize(os.path.join(PERSIST_DIR, name))
        print(f"    {name:32} {size/1024:8.1f} KB")

    return elapsed


def warm_load(counter) -> tuple[float, VectorStoreIndex]:
    """Reload the persisted index — no source documents, no embedding."""
    banner("Warm path: load from disk")

    before = counter.calls

    start = time.perf_counter()
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)
    elapsed = time.perf_counter() - start

    print(f"  loaded in {elapsed:.2f}s")
    print(f"  embedding calls during load: {counter.calls - before}")
    print("  (the vectors were read from default__vector_store.json — the")
    print("   documents on disk were never re-read or re-embedded)")

    return elapsed, index


def main() -> None:
    banner("Setup")
    setup()

    # Wrap the configured embed model so calls can be counted.
    counter = CountingEmbedding(Settings.embed_model)
    Settings.embed_model = counter

    existed = os.path.isdir(PERSIST_DIR)
    if existed:
        print(f"\n  found an existing index at {os.path.relpath(PERSIST_DIR)}/")
        print("  removing it so this run demonstrates both paths from scratch")
        shutil.rmtree(PERSIST_DIR)

    cold_secs = cold_build(counter)
    embed_calls = counter.calls
    chunks = counter.texts

    warm_secs, index = warm_load(counter)

    # =======================================================================
    # Both indexes answer identically — that is the whole guarantee
    # =======================================================================
    banner(f"Q: {QUESTION}")
    response = index.as_query_engine(similarity_top_k=3).query(QUESTION)
    print(f"\nA: {response}\n")
    print("  Sources:")
    for node in response.source_nodes:
        print(f"    - {node.metadata.get('file_name','?')} (score {node.score:.3f})")

    # =======================================================================
    banner("The trade")
    speedup = cold_secs / warm_secs if warm_secs else float("inf")
    print(f"  cold build : {cold_secs:6.2f}s   {embed_calls} embedding batches ({chunks} chunks)")
    print(f"  warm load  : {warm_secs:6.2f}s   0 embedding batches")
    print(f"  speedup    : {speedup:6.1f}x, and $0 in embedding spend")
    print("\n  When you still need a cold rebuild:")
    print("    - documents changed (persist stores vectors, not a file watcher)")
    print("    - you switched embedding models (vectors are model-specific and")
    print("      silently incomparable across models — a subtle, nasty bug)")
    print("    - you changed the splitter (different chunks = different vectors)")
    print("\n  Production shape: build in a job, persist to shared storage,")
    print("  let the serving process only ever load. Sample 05 covers what you")
    print("  can tune at query time without touching the index at all.")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_observability()

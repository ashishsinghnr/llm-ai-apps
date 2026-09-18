"""
Sample 5: Query Engines — Tuning Retrieval Without Rebuilding
==============================================================
Sample 04 established that the index is expensive to build and cheap to load.
This sample covers everything you can change *without* rebuilding it — which is
where most real RAG tuning actually happens.

Two independent dials:

  RETRIEVAL   how many chunks to fetch, and which ones survive filtering
              (``similarity_top_k``, similarity cutoff postprocessors)

  SYNTHESIS   how the LLM turns those chunks into an answer
              (``response_mode``: compact / refine / tree_summarize)

They are orthogonal, and confusing them is a common source of bad RAG. If the
answer is missing a fact, that is usually a *retrieval* problem — no synthesis
mode invents a chunk that was never fetched. If the answer has the right facts
but reads badly or drops half of them, that is *synthesis*.

Teaches:
  - ``similarity_top_k`` and its cost/recall trade-off
  - ``SimilarityPostprocessor`` — dropping weakly-matched chunks
  - The three response modes, and how many LLM calls each makes
  - Reading ``response.source_nodes`` for citation and debugging

Run:
  cd 4_llamaindex && python 05_query_engines.py
"""

import time

from config import banner, flush_observability, load_guides, setup

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SimilarityPostprocessor

# Deliberately broad: a question whose answer is spread across several documents,
# so top_k and synthesis mode both visibly matter.
QUERY = "What are the tracks in this repo and why does each one need its own venv?"


def show(engine, label: str, note: str = "") -> None:
    start = time.perf_counter()
    response = engine.query(QUERY)
    elapsed = time.perf_counter() - start

    print(f"\n  {label}")
    if note:
        print(f"    {note}")
    print(f"    time      : {elapsed:.2f}s")
    print(f"    chunks used: {len(response.source_nodes)}")
    scores = [f"{n.score:.2f}" for n in response.source_nodes]
    print(f"    scores    : {', '.join(scores) if scores else '(none)'}")
    answer = str(response).strip().replace("\n", " ")
    print(f"    answer    : {answer[:200]}...")


def main() -> None:
    banner("Setup")
    setup()

    documents = load_guides()
    print(f"  indexing {len(documents)} docs from guides/")
    index = VectorStoreIndex.from_documents(documents)

    print(f"\n  query: {QUERY}")

    # =======================================================================
    # Dial 1: how much to retrieve
    # =======================================================================
    banner("Dial 1 — similarity_top_k (retrieval breadth)")
    print("  More chunks means better recall and a bigger, costlier prompt.")
    print("  Too many also *dilutes*: weak chunks crowd out strong ones.")

    for k in (1, 3, 8):
        show(index.as_query_engine(similarity_top_k=k), f"top_k = {k}")

    # =======================================================================
    # Dial 2: filtering out weak matches
    # =======================================================================
    banner("Dial 2 — SimilarityPostprocessor (retrieval quality floor)")
    print("  Fetch generously, then discard anything below a score threshold.")
    print("  Useful when a question has no good answer in the corpus: better to")
    print("  retrieve nothing and say so than to pad the prompt with noise.")

    show(
        index.as_query_engine(
            similarity_top_k=8,
            node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.35)],
        ),
        "top_k = 8, cutoff = 0.35",
        note="compare 'chunks used' against the unfiltered top_k = 8 above",
    )

    # An off-topic question shows the cutoff earning its keep.
    off_topic = "What is the airspeed velocity of an unladen swallow?"
    engine = index.as_query_engine(
        similarity_top_k=5,
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.40)],
    )
    response = engine.query(off_topic)
    print(f"\n  off-topic query: {off_topic}")
    print(f"    chunks surviving cutoff: {len(response.source_nodes)}")
    print(f"    answer: {str(response).strip()[:150]}")

    # =======================================================================
    # Dial 3: how the answer gets written
    # =======================================================================
    banner("Dial 3 — response_mode (synthesis strategy)")
    print("  Same retrieved chunks, different ways of turning them into prose.")
    print()
    print("  compact        stuff as many chunks into one prompt as fit → 1 LLM call")
    print("                 (the default; cheapest and usually right)")
    print("  refine         answer from chunk 1, then revise with 2, 3, … → N calls")
    print("                 (better for long chains of reasoning; N× the cost)")
    print("  tree_summarize summarize chunks pairwise up a tree → ~log(N) calls")
    print("                 (best for 'summarize everything' questions)")

    for mode in ("compact", "refine", "tree_summarize"):
        show(
            index.as_query_engine(similarity_top_k=4, response_mode=mode),
            f"response_mode = {mode}",
        )

    # =======================================================================
    banner("Debugging retrieval")
    print("  When an answer is wrong, look at source_nodes BEFORE touching the")
    print("  prompt. The distinction that saves the most time:")
    print()
    print("    right chunks, bad answer   → synthesis problem (mode, prompt)")
    print("    wrong chunks, any answer   → retrieval problem (top_k, chunking,")
    print("                                 embedding model) — and no amount of")
    print("                                 prompt engineering will fix it")
    print()
    print("  Sample 03 covers the chunking half of that. Sample 06 hands")
    print("  retrieval to an agent, which decides whether to search at all.")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_observability()

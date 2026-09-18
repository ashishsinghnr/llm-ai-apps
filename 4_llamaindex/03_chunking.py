"""
Sample 3: Chunking Strategy — The Sample That Fills the Gap
============================================================
In ``1_langchain/08_rag.py`` chunking is one line and one magic number::

    RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)

That reads like a setting. It is actually the highest-leverage decision in a RAG
pipeline: it determines what a "unit of retrievable meaning" is. Split badly and
no amount of prompt engineering recovers the answer, because the relevant
sentence was cut in half and never scored highly enough to retrieve.

This sample runs the SAME query against the SAME corpus through four different
splitters and prints what each one retrieved, so the consequences are visible
rather than theoretical.

The four strategies:

  SentenceSplitter            Split at a token budget, backing off to sentence
                              boundaries. The baseline — this is what the other
                              tracks do.

  MarkdownNodeParser          Split on heading structure. A "## Key decisions"
                              section stays whole no matter how long it is.

  SentenceWindowNodeParser    Index one sentence at a time, but retrieve it
                              along with its neighbours. Precise matching,
                              full context at generation.

  SemanticSplitterNodeParser  Split where consecutive sentences stop being
                              similar — i.e. at real topic boundaries, wherever
                              they happen to fall.

Cost note: the semantic splitter embeds every sentence to find the boundaries,
so it is by far the slowest to build — roughly 50s over the full guides/ corpus
versus 0.2s for the token splitter. To keep this sample runnable it works on a
subset (``SEMANTIC_DOC_LIMIT``); the timings printed at the end make the
trade-off explicit.

Run:
  cd 4_llamaindex && python 03_chunking.py
"""

import time

from config import banner, flush_observability, load_guides, setup

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.node_parser import (
    MarkdownNodeParser,
    SemanticSplitterNodeParser,
    SentenceSplitter,
    SentenceWindowNodeParser,
)
from llama_index.core.postprocessor import MetadataReplacementPostProcessor

# One question whose answer lives inside a specific section of a specific spec —
# the kind of query where chunk boundaries decide success or failure.
QUERY = "Why must llama-index-workflows be pinned, and what breaks without it?"

# The semantic splitter embeds every sentence, so it is ~200x slower to parse
# than the others. Cap its corpus so the sample stays interactive.
SEMANTIC_DOC_LIMIT = 6

# Chunks shorter than this are stray fragments (a lone heading, a table row).
# They pollute retrieval by occupying a top-k slot with almost no signal.
MIN_USEFUL_CHARS = 50


def build(label: str, parser, documents, *, postprocessors=None):
    """Index the corpus with one splitter and report what it retrieved."""
    banner(label)

    start = time.perf_counter()
    nodes = parser.get_nodes_from_documents(documents)
    parse_secs = time.perf_counter() - start

    start = time.perf_counter()
    index = VectorStoreIndex(nodes)
    embed_secs = time.perf_counter() - start

    sizes = sorted(len(n.text) for n in nodes)
    tiny = sum(1 for s in sizes if s < MIN_USEFUL_CHARS)
    print(f"  nodes produced : {len(nodes)}")
    print(f"  chunk chars    : min {sizes[0]}, median {sizes[len(sizes)//2]}, max {sizes[-1]}")
    print(f"  parse time     : {parse_secs:.2f}s")
    print(f"  embed time     : {embed_secs:.2f}s")
    if tiny:
        # Worth calling out: these are a real cost of aggressive splitting.
        print(f"  fragments      : {tiny} chunk(s) under {MIN_USEFUL_CHARS} chars "
              f"({tiny / len(nodes):.0%}) — near-empty retrieval units")

    engine = index.as_query_engine(
        similarity_top_k=2,
        node_postprocessors=postprocessors or [],
    )
    response = engine.query(QUERY)

    print(f"\n  ANSWER: {str(response).strip()[:280]}")
    print("\n  top retrieved chunk:")
    top = response.source_nodes[0]
    text = top.text.strip().replace("\n", " ")
    print(f"    score {top.score:.3f} | {len(top.text)} chars | {top.metadata.get('file_name','?')}")
    print(f"    {text[:220]}...")

    return {
        "label": label,
        "nodes": len(nodes),
        "median": sizes[len(sizes) // 2],
        "parse": parse_secs,
        "embed": embed_secs,
        "score": top.score,
        "docs": len(documents),
    }


def _relevant_subset(documents, limit: int):
    """Pick `limit` documents, keeping any that mention the query's key terms.

    Crude on purpose — the goal is only to guarantee the answer-bearing document
    survives the subsetting, so the semantic splitter is judged on how it splits
    rather than on whether it saw the answer at all.
    """
    terms = ("llama-index-workflows", "FunctionAgent", "unhashable")
    hits = [d for d in documents if any(t in d.text for t in terms)]
    others = [d for d in documents if d not in hits]
    return (hits + others)[:limit]


def main() -> None:
    banner("Setup")
    setup()

    documents = load_guides()
    print(f"  corpus: {len(documents)} markdown files from guides/")
    print(f"\n  query: {QUERY}")

    results = []

    # -----------------------------------------------------------------------
    # 1. Token-budget baseline — what every other track in this repo does
    # -----------------------------------------------------------------------
    results.append(build(
        "1. SentenceSplitter (token budget) — the baseline",
        SentenceSplitter(chunk_size=512, chunk_overlap=50),
        documents,
    ))

    # -----------------------------------------------------------------------
    # 2. Structure-aware — respects the document's own outline
    # -----------------------------------------------------------------------
    results.append(build(
        "2. MarkdownNodeParser (heading structure)",
        MarkdownNodeParser(),
        documents,
    ))

    # -----------------------------------------------------------------------
    # 3. Sentence window — precise match, wide context
    #    MetadataReplacementPostProcessor swaps the matched sentence for its
    #    stored window *after* retrieval, so the LLM sees the surroundings.
    # -----------------------------------------------------------------------
    results.append(build(
        "3. SentenceWindowNodeParser (sentence + window)",
        SentenceWindowNodeParser.from_defaults(
            window_size=3,
            window_metadata_key="window",
            original_text_metadata_key="original_text",
        ),
        documents,
        postprocessors=[MetadataReplacementPostProcessor(target_metadata_key="window")],
    ))

    # -----------------------------------------------------------------------
    # 4. Semantic — split where the topic actually changes
    #    Runs on a subset: this parser embeds every sentence to find boundaries,
    #    which takes ~50s over the full corpus. The subset is chosen by keyword
    #    so the document holding the answer is definitely included — otherwise
    #    the comparison would be measuring corpus size, not splitter quality.
    # -----------------------------------------------------------------------
    subset = _relevant_subset(documents, SEMANTIC_DOC_LIMIT)
    print(f"\n  (semantic splitter runs on {len(subset)} of {len(documents)} docs "
          f"for speed — see note in the comparison table)")
    results.append(build(
        "4. SemanticSplitterNodeParser (embedding similarity)",
        SemanticSplitterNodeParser(
            buffer_size=1,
            breakpoint_percentile_threshold=95,
            embed_model=Settings.embed_model,
        ),
        subset,
    ))

    # =======================================================================
    # Side by side
    # =======================================================================
    banner("Comparison")
    print(f"  {'strategy':<34} {'docs':>5} {'nodes':>6} {'median':>7} {'parse':>7} {'top':>6}")
    print(f"  {'-'*34} {'-'*5} {'-'*6} {'-'*7} {'-'*7} {'-'*6}")
    for r in results:
        name = r["label"].split(" — ")[0][3:][:33]
        print(f"  {name:<34} {r['docs']:>5} {r['nodes']:>6} {r['median']:>7} "
              f"{r['parse']:>6.2f}s {r['score']:>6.3f}")
    print("\n  'top' = similarity score of the best-matching chunk for the query.")
    print("  Row 4 ran on fewer docs (see above), so compare its parse time")
    print("  per document, not its absolute value — it is the outlier by ~200x.")

    banner("How to choose")
    print("  SentenceSplitter    — default. Predictable cost, no assumptions about")
    print("                        the source format. Start here.")
    print("  MarkdownNodeParser  — structured docs (specs, wikis, API reference).")
    print("                        Keeps a section's argument intact.")
    print("  SentenceWindow      — dense factual lookup where the answer is one")
    print("                        sentence but needs surrounding context to read.")
    print("  SemanticSplitter    — long unstructured prose with drifting topics.")
    print("                        Pay the extra embedding cost only when the")
    print("                        source has no usable structure to exploit.")
    print("\n  Note the median chunk sizes: the same corpus produces very")
    print("  differently-shaped retrieval units. That shape is what decides")
    print("  whether the answer survives the split.")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_observability()

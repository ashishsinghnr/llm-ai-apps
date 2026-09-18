"""
Sample 2: Ingesting Real Documents
====================================
Every RAG sample in this repo up to now — all six of them — indexes the same
five hardcoded strings. Real RAG work starts one step earlier: getting messy
files off disk and into an index.

This sample points ``SimpleDirectoryReader`` at the repo's own ``guides/``
folder and answers questions about *this project*.

Teaches:
  - ``SimpleDirectoryReader`` — recursive load, extension filtering
  - ``Document.metadata`` — where the text came from, which is what makes a
    citation possible
  - Why you filter generated files out of a corpus
  - ``exclude_llm_metadata_keys`` — metadata the retriever sees but the LLM
    should not waste context on

Why metadata matters:
  Without ``file_name`` on each chunk, a retrieved answer is unattributable —
  the model can tell you a fact but not where it came from. This is the single
  biggest practical difference between a demo and something you would ship.

Run:
  cd 4_llamaindex && python 02_ingest_real_docs.py
"""

from collections import Counter

from config import GUIDES_DIR, SKIP_FILES, banner, flush_observability, load_guides, setup

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

QUESTIONS = [
    "What learning tracks does this repo contain, and what is each one for?",
    "Why do learn_mcp and learn_ahp keep their names instead of being numbered?",
    "Which venv should I use for the CrewAI track?",
]


def main() -> None:
    banner("Setup")
    setup()
    print(f"  corpus: {GUIDES_DIR}")

    # =======================================================================
    # Step 1: Load — what the reader gives you before any splitting happens
    # =======================================================================
    banner("Step 1: Loading files from disk")

    raw = SimpleDirectoryReader(
        GUIDES_DIR,
        recursive=True,          # walk subdirectories (interview-prep/, superpowers/)
        required_exts=[".md"],   # skip _pdf.css and anything else non-markdown
    ).load_data()

    print(f"  SimpleDirectoryReader returned {len(raw)} Documents")
    print("\n  Metadata attached to every Document:")
    for key, value in sorted(raw[0].metadata.items()):
        print(f"    {key:20} {str(value)[:52]}")

    # =======================================================================
    # Step 2: Filter — a merged copy would double-count every chunk in it
    # =======================================================================
    banner("Step 2: Filtering generated artifacts")

    documents = load_guides()
    dropped = len(raw) - len(documents)
    print(f"  dropped {dropped} generated file(s): {', '.join(SKIP_FILES)}")
    print(f"  {len(documents)} Documents remain")
    print("\n  Why: guides/interview-prep/_merged.md is a concatenation of the")
    print("  other interview-prep files. Indexing it duplicates that content,")
    print("  so retrieval returns the same passage twice and crowds out others.")

    total_chars = sum(len(d.text) for d in documents)
    print(f"\n  corpus size: {total_chars:,} characters across {len(documents)} files")

    def subdir(doc) -> str:
        rel = doc.metadata["file_path"].replace(GUIDES_DIR, "").strip("/")
        return rel.rsplit("/", 1)[0] + "/" if "/" in rel else "(top level)"

    by_dir = Counter(subdir(d) for d in documents)
    print("\n  files per directory:")
    for directory, count in sorted(by_dir.items()):
        print(f"    {count:3}  {directory}")

    # =======================================================================
    # Step 3: Keep file_name out of the embedding, but keep it for citation
    # =======================================================================
    banner("Step 3: Controlling what the LLM sees")

    for doc in documents:
        # Timestamps and byte sizes are noise in a prompt — they burn context
        # without helping the answer. They stay on the Document for filtering,
        # they just do not get injected into the LLM's context window.
        doc.excluded_llm_metadata_keys = [
            "file_size", "creation_date", "last_modified_date", "file_path",
        ]
        doc.excluded_embed_metadata_keys = [
            "file_size", "creation_date", "last_modified_date", "file_path",
        ]

    print("  excluded from LLM context + embeddings:")
    print("    file_size, creation_date, last_modified_date, file_path")
    print("  kept: file_name  → so answers can cite their source")

    # =======================================================================
    # Step 4: Index and query
    # =======================================================================
    banner("Step 4: Building the index")
    index = VectorStoreIndex.from_documents(documents)
    print(f"  embedded and indexed {len(documents)} documents")

    query_engine = index.as_query_engine(similarity_top_k=4)

    for question in QUESTIONS:
        banner(f"Q: {question}")
        response = query_engine.query(question)
        print(f"\nA: {response}\n")
        print("  Sources:")
        seen = set()
        for node in response.source_nodes:
            name = node.metadata.get("file_name", "?")
            if name in seen:
                continue
            seen.add(name)
            print(f"    - {name} (score {node.score:.3f})")

    banner("Next")
    print("  These answers came from chunks split purely by token count.")
    print("  03_chunking.py shows how much the split strategy changes what")
    print("  gets retrieved — on this same corpus.")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_observability()

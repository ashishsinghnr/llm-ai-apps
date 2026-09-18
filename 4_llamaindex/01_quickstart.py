"""
Sample 1: Quickstart — RAG in Five Lines
==========================================
This sample indexes the EXACT same five documents as
``1_langchain/08_rag.py``, on purpose, so you can put the two files
side by side and see what a high-level abstraction buys and costs.

  1_langchain/08_rag.py  ~90 lines: you assemble the pipeline by hand —
                         splitter → embeddings → vector store → retriever →
                         prompt template → chain function.

  this file             ~2 lines of actual pipeline:
                            index = VectorStoreIndex.from_documents(docs)
                            index.as_query_engine().query(question)

Teaches:
  - ``VectorStoreIndex.from_documents`` — split + embed + store in one call
  - ``as_query_engine()`` — retrieve + prompt + generate in one call
  - What those two calls hide (see the printed breakdown)

The trade-off: LlamaIndex is faster to write and harder to see into. When you
need to inspect or customize a stage, the LangChain version is more honest about
where the seams are. Sample 03 (chunking) and 05 (query engines) show how to
reach back into those hidden stages when you need to.

Run:
  cd 4_llamaindex && python 01_quickstart.py
"""

from config import banner, flush_observability, setup

from llama_index.core import Document, VectorStoreIndex

# ===========================================================================
# The same five documents as 1_langchain/08_rag.py — verbatim, for comparison
# ===========================================================================

DOCUMENTS = [
    """LangChain is an open-source framework for building applications powered by
    large language models (LLMs). It was created by Harrison Chase in October 2022.
    LangChain provides modular abstractions for working with LLMs, including prompt
    templates, chains, agents, memory, and retrievers. It supports multiple LLM
    providers including OpenAI, Google, Anthropic, and open-source models.""",

    """Retrieval Augmented Generation (RAG) is a technique that enhances LLM responses
    by retrieving relevant documents from a knowledge base before generating an answer.
    RAG was introduced by Facebook AI Research in 2020. The key advantage is that RAG
    allows models to access up-to-date or domain-specific information without retraining.
    RAG reduces hallucinations by grounding responses in actual source documents.""",

    """Vector embeddings are numerical representations of text that capture semantic
    meaning. Similar texts have embeddings that are close together in vector space.
    Common embedding models include OpenAI's text-embedding-3-small, Google's
    text-embedding-004, and open-source models like sentence-transformers. Embeddings
    are stored in vector databases like Pinecone, Chroma, FAISS, or Weaviate for
    efficient similarity search.""",

    """LangGraph is a library built on top of LangChain for creating stateful,
    multi-actor applications. It uses a graph-based approach where nodes represent
    computation steps and edges define the flow between them. LangGraph supports
    conditional edges, cycles, and human-in-the-loop patterns. It is ideal for
    building complex agent workflows that go beyond simple linear chains.""",

    """Agents in LangChain are systems that use LLMs to decide which tools to call
    and in what order. The most common pattern is ReAct (Reason + Act), where the
    LLM thinks step-by-step, calls a tool, observes the result, and repeats until
    it has an answer. Tools are Python functions decorated with @tool that the agent
    can invoke. Multi-agent systems coordinate multiple specialized agents.""",
]

QUESTIONS = [
    "Who created LangChain and when?",
    "Why does RAG reduce hallucinations?",
    "What is the difference between LangChain and LangGraph?",
]


def main() -> None:
    banner("Setup")
    setup()

    # =======================================================================
    # The whole pipeline: two calls
    # =======================================================================
    banner("Building the index")

    documents = [Document(text=t) for t in DOCUMENTS]
    index = VectorStoreIndex.from_documents(documents)

    print(f"  Indexed {len(documents)} documents")
    print("\n  What from_documents() just did for you:")
    print("    1. split each Document into Nodes (SentenceSplitter, ~1024 tokens)")
    print("    2. called the embedding model once per Node")
    print("    3. stored vectors + text in an in-memory SimpleVectorStore")
    print("  → 1_langchain/08_rag.py spends ~40 lines on these three steps.")

    query_engine = index.as_query_engine(similarity_top_k=3)

    print("\n  What as_query_engine() wires up:")
    print("    4. a retriever (top-k cosine similarity over those vectors)")
    print("    5. a prompt template that injects retrieved context")
    print("    6. a response synthesizer that calls the LLM")
    print("  → another ~40 lines in the LangChain version.")

    # =======================================================================
    # Ask questions
    # =======================================================================
    for question in QUESTIONS:
        banner(f"Q: {question}")
        response = query_engine.query(question)
        print(f"\nA: {response}\n")

        # source_nodes is how you see what was actually retrieved — the part
        # the abstraction hides by default.
        print("  Retrieved from:")
        for i, node in enumerate(response.source_nodes, 1):
            preview = node.text.strip().replace("\n", " ")[:70]
            print(f"    {i}. (score {node.score:.3f}) {preview}...")

    banner("Compare")
    print("  Same five documents, same three questions, ~90 fewer lines:")
    print("    1_langchain/08_rag.py       — every stage explicit")
    print("    4_llamaindex/01_quickstart.py — every stage inferred")
    print("\n  Next: 02_ingest_real_docs.py drops the hardcoded strings and")
    print("  indexes this repo's actual documentation instead.")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_observability()

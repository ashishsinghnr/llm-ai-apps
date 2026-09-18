"""
Sample 6: Agentic RAG — Letting the Agent Decide
==================================================
Samples 01-05 always retrieve. Every query hits the vector store, even
"What is 2+2?". Agentic RAG hands the query engine to an agent *as a tool* and
lets it decide whether searching is worth it.

  general-knowledge question   → answer directly, no retrieval
  repo-specific question       → call search_docs, then answer from results
  multi-part question          → possibly several searches

This is the third implementation of the same pattern in this repo. Read them
side by side — the pattern is identical, the ergonomics are not:

  1_langchain/10_agentic_rag.py    @tool decorator + create_agent()
  3_pydantic_ai/10_agentic_rag.py  @agent.tool + typed deps
  this file                        QueryEngineTool + FunctionAgent

Teaches:
  - ``QueryEngineTool`` — wrapping a query engine as a callable tool
  - Why the tool *description* is the whole ballgame for routing
  - ``FunctionAgent`` and its async-only API

Two gotchas, both verified the hard way:
  1. ``llama-index-workflows`` must be pinned to 2.19.1. On 2.24.0 constructing
     a FunctionAgent run raises ``TypeError: unhashable type: 'FunctionAgent'``
     from inside the workflows serializer cache. See setup/requirements.txt.
  2. ``agent.run()`` must be awaited inside a running event loop. Wrapping it as
     ``asyncio.run(agent.run(...))`` raises ``RuntimeError: no running event
     loop`` — hence the ``async def main()`` below.

Run:
  cd 4_llamaindex && python 06_agentic_rag.py
"""

import asyncio

from config import banner, flush_observability, load_guides, setup

from llama_index.core import VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import QueryEngineTool

QUESTIONS = [
    # Needs the knowledge base — this fact exists only in this repo's docs.
    ("repo-specific", "Why do learn_mcp and learn_ahp keep non-numeric names?"),
    # Needs no retrieval at all — the agent should answer from its own weights.
    ("general", "What is 12 times 12? Reply with just the number."),
    # Needs the knowledge base, and probably more than one search.
    ("multi-part", "Which venvs does this repo use, and which track uses each?"),
]


async def main() -> None:
    banner("Setup")
    setup()

    documents = load_guides()
    print(f"  indexing {len(documents)} docs from guides/")
    index = VectorStoreIndex.from_documents(documents)

    # =======================================================================
    # The tool description IS the routing logic
    # =======================================================================
    # The agent never sees the corpus — only this description. If it is vague
    # ("searches documents"), the agent either over-retrieves for trivia or
    # skips retrieval when it was needed. Be specific about what is *in* here
    # and what is not.
    search_tool = QueryEngineTool.from_defaults(
        query_engine=index.as_query_engine(similarity_top_k=4),
        name="search_docs",
        description=(
            "Search the llmapps repository's own documentation: its learning "
            "tracks (LangChain, CrewAI, Pydantic AI, LlamaIndex), folder "
            "layout, virtualenv setup, architecture decisions, and design "
            "specs. Use this for any question about THIS repository's "
            "structure, conventions, or history. Do NOT use it for general "
            "programming knowledge, arithmetic, or public facts."
        ),
    )

    agent = FunctionAgent(
        tools=[search_tool],
        system_prompt=(
            "You answer questions about the llmapps repository. Use search_docs "
            "when a question concerns this specific repository. Answer directly "
            "from your own knowledge when it does not — do not search for "
            "arithmetic or general facts. Be concise."
        ),
    )

    print("\n  tool exposed to the agent:")
    print(f"    name: {search_tool.metadata.name}")
    print(f"    description: {search_tool.metadata.description[:70]}...")

    # =======================================================================
    # Run each question and watch the routing decision
    # =======================================================================
    for kind, question in QUESTIONS:
        banner(f"[{kind}] {question}")

        handler = agent.run(question)

        # Stream the agent's tool calls so the decision is visible rather than
        # inferred. This is the part worth watching: whether it searched.
        searched = 0
        async for event in handler.stream_events():
            name = type(event).__name__
            if name == "ToolCall":
                searched += 1
                query = getattr(event, "tool_kwargs", {})
                print(f"  → called {getattr(event, 'tool_name', '?')}({query})")

        response = await handler

        print(f"\n  retrievals: {searched}")
        print(f"  answer: {str(response).strip()[:300]}")

        expected = "0" if kind == "general" else "1+"
        verdict = (
            "as expected" if (searched == 0) == (kind == "general") else "UNEXPECTED"
        )
        print(f"  (expected {expected} retrievals — {verdict})")

    # =======================================================================
    banner("Why this matters")
    print("  Plain RAG (01-05) pays for retrieval on every single query:")
    print("    - one embedding call for the question")
    print("    - a vector search")
    print("    - N chunks of prompt tokens, whether or not they helped")
    print()
    print("  For '12 times 12' all of that is waste, and the retrieved chunks")
    print("  actively make the answer worse by filling context with irrelevant")
    print("  repo documentation.")
    print()
    print("  The cost moves rather than vanishing: the agent needs an extra LLM")
    print("  round trip to make the decision. Worth it when a meaningful share")
    print("  of traffic needs no retrieval; not worth it when nearly all of it")
    print("  does — in which case plain RAG is the cheaper design.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        flush_observability()

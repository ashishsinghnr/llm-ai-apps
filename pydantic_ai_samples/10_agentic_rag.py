"""
Sample 10: Agentic RAG (Pydantic AI)
=====================================
Plain RAG (sample 08) ALWAYS retrieves. Agentic RAG gives retrieval to the
agent as a *tool* and lets it decide whether to search at all:

  - General-knowledge question  → answer directly, no retrieval
  - Company-specific question   → call search_docs, then answer from results

The agent reasons about when it actually needs the knowledge base, which saves
retrieval calls and avoids polluting simple answers with irrelevant context.

Run:
  python pydantic_ai_samples/10_agentic_rag.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability, embed_texts

from pydantic_ai import Agent

# Company-specific knowledge the model could NOT know from pretraining.
DOCS = [
    "Acme Cloud's refund policy: full refund within 30 days of purchase, no questions asked.",
    "Acme Cloud Pro costs $49/month and includes 1 TB of storage and priority support.",
    "Acme Cloud support hours are Monday–Friday, 9am–6pm Pacific Time.",
    "Acme Cloud's uptime SLA is 99.95%, with service credits issued for any breach.",
]

_DOC_VECTORS = None


def _doc_vectors():
    global _DOC_VECTORS
    if _DOC_VECTORS is None:
        _DOC_VECTORS = embed_texts(DOCS)
    return _DOC_VECTORS


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def demo(model, label):
    agent = Agent(
        model,
        instructions=(
            "Answer the user's question. Use the `search_docs` tool ONLY when you need "
            "Acme Cloud–specific facts (pricing, policies, support). For general knowledge, "
            "answer directly without searching."
        ),
    )

    @agent.tool_plain
    def search_docs(query: str) -> str:
        """Search Acme Cloud's internal knowledge base for product, pricing, and policy facts."""
        qv = embed_texts([query])[0]
        scored = sorted(zip(DOCS, _doc_vectors()), key=lambda d: _cosine(qv, d[1]), reverse=True)
        return "\n".join(doc for doc, _ in scored[:2])

    questions = [
        "What is the capital of France?",          # general → no search expected
        "What is Acme Cloud's refund policy?",     # company-specific → should search
        "How much does Acme Cloud Pro cost?",      # company-specific → should search
    ]

    for q in questions:
        print(f"\nQ: {q}")
        print(f"  A: {agent.run_sync(q).output}")


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

"""
Sample 7: Routing (Pydantic AI)
================================
LangChain sample 07 used a LangGraph StateGraph with conditional edges to
route a request to the right handler. In Pydantic AI the same idea is simpler:
a classifier agent returns a typed category, and plain Python dispatches to a
specialized handler agent.

  classify ──┬──▶ technical handler
             ├──▶ billing handler
             └──▶ general handler

No graph library required — `output_type=Literal[...]` gives you a validated
category to switch on.

Run:
  python pydantic_ai_samples/07_routing.py
"""

import os
import sys
from typing import Literal

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic_ai import Agent

Category = Literal["technical", "billing", "general"]


def demo(model, label):
    # The classifier's typed output is the "conditional edge".
    classifier = Agent(
        model,
        output_type=Category,
        # Gemini occasionally returns an off-schema value for a bare Literal;
        # allow a few retries so a transient miss self-corrects.
        retries=3,
        instructions="Classify the support request into exactly one category: technical, billing, or general.",
    )

    handlers = {
        "technical": Agent(model, instructions="You are a technical support engineer. Be precise and practical."),
        "billing": Agent(model, instructions="You are a billing specialist. Be clear about charges and refunds."),
        "general": Agent(model, instructions="You are a friendly general support agent. Keep it brief."),
    }

    queries = [
        "My app crashes every time I click the export button.",
        "I was charged twice this month — can I get a refund?",
        "What are your customer support hours?",
    ]

    for q in queries:
        category = classifier.run_sync(q).output
        answer = handlers[category].run_sync(q).output
        print(f"\nQuery: {q}")
        print(f"  → routed to: {category}")
        print(f"  {answer}")


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

"""
Sample 11: Human-in-the-Loop (Pydantic AI)
===========================================
Production agents must not take irreversible actions (refunds, cancellations,
deletions) without a human check. LangChain sample 11 used LangGraph's
`interrupt()` + a checkpointer to pause and resume.

pydantic-graph 2.0 has NO built-in checkpointer/persistence, so we express the
same safety pattern with an explicit approval gate in ordinary control flow:

  classify → is it sensitive?
                 ├─ no  → execute
                 └─ yes → ask human → approved? execute : deny

The human decision is simulated here (preset per scenario) the same way the
LangChain sample passed `human_decision`. In a real app, the approval step is
where you'd block on a UI, a Slack message, or a ticket — and you could persist
state with an external store, or step through a graph with `graph.iter()`.

Run:
  python pydantic_ai_samples/11_human_in_the_loop.py
"""

import os
import sys
from typing import Literal

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic import BaseModel, Field
from pydantic_ai import Agent

SENSITIVE = {"refund", "cancel"}


class ActionPlan(BaseModel):
    """Classifier output: what the customer is asking us to do."""
    action: Literal["status", "refund", "cancel"] = Field(description="The requested action")
    reason: str = Field(description="One-line justification for the classification")


def human_approval(action: str, query: str, decision: bool) -> bool:
    """Stand-in for a real approval gate (UI / Slack / ticket)."""
    print(f"  ** APPROVAL REQUIRED ** — agent wants to '{action}' for: {query!r}")
    print(f"  >> human responds: {'APPROVED' if decision else 'DENIED'}")
    return decision


def demo(model, label):
    classifier = Agent(
        model,
        output_type=ActionPlan,
        instructions="Classify the customer request into an action: status, refund, or cancel.",
    )
    executor = Agent(
        model,
        instructions=(
            "You are a support agent. Confirm the completed action to the customer in 2 sentences "
            "of plain prose — no JSON, no code blocks, no markdown."
        ),
    )

    scenarios = [
        ("A: non-sensitive (flows through)", "What's the status of order #1234?", None),
        ("B: sensitive — APPROVED", "I want a refund for order #5678, the item arrived damaged.", True),
        ("C: sensitive — DENIED", "Cancel order #9012 immediately.", False),
    ]

    for title, query, decision in scenarios:
        print(f"\n[{title}]\n  Query: {query}")
        plan = classifier.run_sync(query).output
        sensitive = plan.action in SENSITIVE
        print(f"  classified: action={plan.action} sensitive={sensitive}")

        if sensitive and not human_approval(plan.action, query, bool(decision)):
            print("  Result: request DENIED by supervisor — no action taken.")
            continue

        result = executor.run_sync(
            f"Write a brief confirmation to the customer that their '{plan.action}' "
            f"request has been completed. Original request: {query}"
        )
        print(f"  Result: {result.output}")


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

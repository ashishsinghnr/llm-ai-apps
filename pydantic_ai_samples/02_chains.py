"""
Sample 2: Composing Agents (Chains) — Pydantic AI
==================================================
LangChain has LCEL (`prompt | llm | parser`) to wire steps into a pipeline.
Pydantic AI doesn't need a special pipe syntax — you compose agents with plain
Python: the typed output of one agent becomes the input of the next.

This sample shows a two-step "chain":
  1. A FACT agent returns a *structured* list of facts (typed output).
  2. A WRITER agent turns those facts into a short, engaging tweet.

The structured intermediate is the key idea: because step 1 returns a
validated Pydantic object, step 2 receives clean, predictable data — no string
parsing between stages.

Run:
  python pydantic_ai_samples/02_chains.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic import BaseModel, Field
from pydantic_ai import Agent


class Facts(BaseModel):
    """Structured output of step 1 — the typed hand-off between stages."""
    topic: str = Field(description="The subject the facts are about")
    facts: list[str] = Field(description="3 concise, factual bullet points")


def demo(model, label):
    fact_agent = Agent(
        model,
        output_type=Facts,
        instructions="Extract exactly 3 concise, factual bullet points about the topic.",
    )
    writer = Agent(
        model,
        instructions="Write ONE engaging tweet (<=280 chars) from the supplied facts. No hashtags spam.",
    )

    topic = "the Python programming language"

    # --- Step 1: structured facts ---
    print(f"Step 1 — extract facts about: {topic}\n" + "-" * 40)
    facts = fact_agent.run_sync(f"Topic: {topic}").output
    for f in facts.facts:
        print(f"  • {f}")

    # --- Step 2: feed step 1's output into step 2 ---
    print("\nStep 2 — write a tweet from those facts\n" + "-" * 40)
    tweet = writer.run_sync("Facts:\n" + "\n".join(facts.facts)).output
    print(tweet)


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

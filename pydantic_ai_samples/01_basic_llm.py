"""
Sample 1: Basic Agent + Instructions (Pydantic AI)
===================================================
The simplest Pydantic AI application — the counterpart to LangChain sample 01.
It teaches:
  - How to create an Agent bound to a model
  - Static `instructions` (the system prompt) vs dynamic, deps-driven instructions
    (Pydantic AI's idiomatic replacement for LangChain prompt templates)
  - How to run the agent and read `result.output`

This script runs the SAME examples against BOTH providers (OpenAI + Google)
through the NERD proxy and prints both, so you can compare them side by side.

Run:
  python pydantic_ai_samples/01_basic_llm.py
"""

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(__file__))  # so `from config import ...` works anywhere
from config import setup_observability, run_both_providers, flush_observability

from pydantic_ai import Agent, RunContext


@dataclass
class Topic:
    """Dependency that parameterizes the tutor agent's instructions."""
    name: str


def demo(model, label):
    # -------------------------------------------------------------------
    # Example A: a plain agent with static instructions
    # -------------------------------------------------------------------
    print("Example A: Direct call\n" + "-" * 40)
    assistant = Agent(model, instructions="You are a helpful assistant. Answer concisely.")
    print(assistant.run_sync("What are 3 key benefits of using Pydantic AI?").output)

    # -------------------------------------------------------------------
    # Example B: dynamic instructions (the "prompt template" analog)
    # `@agent.instructions` is recomputed each run from the injected deps —
    # the Pydantic-native way to parameterize the system prompt.
    # -------------------------------------------------------------------
    tutor = Agent(model, deps_type=Topic)

    @tutor.instructions
    def for_topic(ctx: RunContext[Topic]) -> str:
        return f"You explain {ctx.deps.name} concepts in simple terms."

    print("\nExample B: Dynamic instructions (topic = Python programming)\n" + "-" * 40)
    print(tutor.run_sync(
        "What is a decorator and when should I use one?",
        deps=Topic("Python programming"),
    ).output)

    # -------------------------------------------------------------------
    # Example C: reuse the same agent with different deps
    # -------------------------------------------------------------------
    print("\nExample C: Same agent, topic = Machine Learning\n" + "-" * 40)
    print(tutor.run_sync(
        "Explain overfitting in one paragraph.",
        deps=Topic("Machine Learning"),
    ).output)


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

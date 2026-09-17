"""
Sample 9: Structured Output (Pydantic AI)
==========================================
Structured output is Pydantic AI's headline feature. Declare `output_type` as a
Pydantic model and the agent returns a validated instance — no JSON parsing,
no string wrangling. `result.output` IS a typed object.

This sample also shows an `@agent.output_validator`: a post-validation hook
that can raise `ModelRetry` to make the model fix bad output automatically.

Run:
  python pydantic_ai_samples/09_structured_output.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext


class Person(BaseModel):
    """The structured shape we want extracted from free text."""
    name: str = Field(description="Full name")
    age: int = Field(description="Age in years")
    occupation: str = Field(description="Job title or role")
    skills: list[str] = Field(description="Notable skills mentioned")


def demo(model, label):
    agent = Agent(
        model,
        output_type=Person,
        instructions="Extract the person's details from the text into the structured form.",
    )

    @agent.output_validator
    def sane_age(ctx: RunContext[None], person: Person) -> Person:
        # If the model produced an implausible age, ask it to try again.
        if not 0 < person.age < 130:
            raise ModelRetry(f"Age {person.age} is implausible — re-read the text and correct it.")
        return person

    texts = [
        "Maria is a 34-year-old data scientist skilled in Python, SQL, and machine learning.",
        "Dr. James Okoro, 51, is a cardiologist who also lectures and mentors residents.",
    ]

    for text in texts:
        person = agent.run_sync(text).output  # a validated Person instance
        print(f"\nText: {text}")
        print(f"  → {person!r}")
        print(f"  name={person.name} | age={person.age} | skills={person.skills}")


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

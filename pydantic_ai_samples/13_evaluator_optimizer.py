"""
Sample 13: Evaluator-Optimizer — pydantic-graph (Pydantic AI)
=============================================================
The second `pydantic-graph` showcase, chosen because the pattern is a true
*cycle*: a generator writes, an evaluator grades, and on rejection control
loops back to the generator with feedback — until the output is accepted or a
max-iteration cap is hit.

  Generate ─▶ Evaluate ──(acceptable or max iters)──▶ End
      ▲                                  │
      └──────────(needs_improvement)─────┘

Key pydantic-graph 2.0 concepts:
  - A node returning `Generate | End[str]` creates the loop edge.
  - Shared State carries the draft, feedback, grade, and iteration counter
    across cycles.
  - The evaluator uses structured output (a graded verdict) to drive routing.

Run:
  python pydantic_ai_samples/13_evaluator_optimizer.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from typing import Any, Literal

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_graph import BaseNode, End, GraphBuilder, GraphRunContext, StepContext


class Evaluation(BaseModel):
    """The evaluator's structured verdict."""
    grade: Literal["acceptable", "needs_improvement"] = Field(description="Overall judgement")
    feedback: str = Field(description="Specific, actionable feedback when needs_improvement")


@dataclass
class State:
    context: str
    draft: str = ""
    feedback: str = ""
    grade: str = ""
    iteration: int = 0
    max_iterations: int = 3


@dataclass
class Deps:
    model: Any


@dataclass
class Generate(BaseNode[State, Deps, str]):
    """Write the first draft, or revise using the evaluator's feedback."""

    async def run(self, ctx: GraphRunContext[State, Deps]) -> Evaluate:
        ctx.state.iteration += 1
        agent = Agent(
            ctx.deps.model,
            instructions="Write a professional email (3-5 sentences) WITH a subject line. Clear and direct.",
        )
        if ctx.state.feedback:
            print(f"  [Generate] revision #{ctx.state.iteration} (applying feedback)")
            prompt = (
                f"Original request: {ctx.state.context}\n\n"
                f"Previous draft:\n{ctx.state.draft}\n\n"
                f"Revise it to address this feedback:\n{ctx.state.feedback}"
            )
        else:
            print("  [Generate] initial draft")
            prompt = ctx.state.context
        ctx.state.draft = (await agent.run(prompt)).output
        return Evaluate()


@dataclass
class Evaluate(BaseNode[State, Deps, str]):
    """Grade the draft; loop back on rejection, end on acceptance/cap."""

    async def run(self, ctx: GraphRunContext[State, Deps]) -> Generate | End[str]:
        evaluator = Agent(
            ctx.deps.model,
            output_type=Evaluation,
            instructions=(
                "Grade the email on tone, clarity, conciseness (3-5 sentences), completeness, "
                "and presence of a subject line. Return 'acceptable' if all pass, otherwise "
                "'needs_improvement' with specific feedback."
            ),
        )
        verdict = (await evaluator.run(f"Request: {ctx.state.context}\n\nEmail:\n{ctx.state.draft}")).output
        ctx.state.grade = verdict.grade
        ctx.state.feedback = verdict.feedback
        print(f"  [Evaluate] grade={verdict.grade}")

        if verdict.grade == "acceptable":
            print("  [Evaluate] accepted ✔")
            return End(ctx.state.draft)
        if ctx.state.iteration >= ctx.state.max_iterations:
            print(f"  [Evaluate] max iterations ({ctx.state.max_iterations}) reached — accepting as-is")
            return End(ctx.state.draft)
        print("  [Evaluate] needs improvement — looping back")
        return Generate()


_g = GraphBuilder(state_type=State, deps_type=Deps, output_type=str)


@_g.step
async def start(ctx: StepContext[State, Deps, str]) -> Generate:
    return Generate()


_g.add(_g.node(Generate), _g.node(Evaluate), _g.edge_from(_g.start_node).to(start))
email_graph = _g.build()


def demo(model, label):
    async def run_example(title: str, context: str):
        print(f"\n[{title}]\n  Context: {context}\n" + "=" * 60)
        state = State(context=context)
        final_email = await email_graph.run(state=state, deps=Deps(model=model))
        print(f"\n  FINAL EMAIL (after {state.iteration} iteration(s), grade={state.grade}):")
        print("  " + "-" * 56)
        print(final_email)

    asyncio.run(run_example(
        "Complaint email (must stay professional)",
        "Write an email to a vendor: their latest update broke our integration and we need an "
        "urgent fix. I'm frustrated but it must stay professional.",
    ))


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

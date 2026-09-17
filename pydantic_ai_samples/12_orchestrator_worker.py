"""
Sample 12: Orchestrator-Worker — pydantic-graph (Pydantic AI)
=============================================================
This is one of two samples that showcase `pydantic-graph` (Pydantic AI's
LangGraph-equivalent state-machine library), because the pattern is genuinely
graph-shaped: an orchestrator plans subtasks, workers run in parallel, and a
synthesizer combines the results.

  Plan ─▶ Work (parallel workers via asyncio.gather) ─▶ Synthesize ─▶ End

Key pydantic-graph 2.0 concepts:
  - Nodes are @dataclass subclasses of BaseNode with an async `run`.
  - State (shared, mutable) and Deps (read-only injection) flow via GraphRunContext.
  - GraphBuilder assembles the nodes; `await graph.run(state=..., deps=...)` executes.
  - Parallelism is plain `asyncio.gather` inside a node — the LLM decides HOW MANY
    sections to write, so the worker count is dynamic.

Run:
  python pydantic_ai_samples/12_orchestrator_worker.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_graph import BaseNode, End, GraphBuilder, GraphRunContext, StepContext


# ── Schemas, state, and deps ──────────────────────────────────────────
class Section(BaseModel):
    title: str = Field(description="Section title")
    description: str = Field(description="What this section should cover")


class ReportPlan(BaseModel):
    sections: list[Section] = Field(description="3 sections for a concise report")


@dataclass
class State:
    topic: str
    sections: list[Section] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    report: str = ""


@dataclass
class Deps:
    model: Any  # the Pydantic AI model for this provider run


# ── Nodes ─────────────────────────────────────────────────────────────
@dataclass
class Plan(BaseNode[State, Deps, str]):
    """Orchestrator: decide what sections to write."""

    async def run(self, ctx: GraphRunContext[State, Deps]) -> Work:
        orchestrator = Agent(
            ctx.deps.model,
            output_type=ReportPlan,
            instructions="Plan exactly 3 concise sections for a short report. Each: a title and a one-line description.",
        )
        plan = (await orchestrator.run(f"Plan a report on: {ctx.state.topic}")).output
        ctx.state.sections = plan.sections
        print(f"  [Plan] {len(plan.sections)} sections: {[s.title for s in plan.sections]}")
        return Work()


@dataclass
class Work(BaseNode[State, Deps, str]):
    """Workers: write every section in parallel."""

    async def run(self, ctx: GraphRunContext[State, Deps]) -> Synthesize:
        writer = Agent(ctx.deps.model, instructions="Write a concise 3-4 sentence report section. Factual, no fluff.")

        async def write(section: Section) -> str:
            result = await writer.run(f"Section: {section.title}\nCover: {section.description}")
            return f"## {section.title}\n{result.output}"

        print(f"  [Work] writing {len(ctx.state.sections)} sections in parallel…")
        ctx.state.completed = list(await asyncio.gather(*(write(s) for s in ctx.state.sections)))
        return Synthesize()


@dataclass
class Synthesize(BaseNode[State, Deps, str]):
    """Synthesizer: combine sections into one report."""

    async def run(self, ctx: GraphRunContext[State, Deps]) -> End[str]:
        synth = Agent(
            ctx.deps.model,
            instructions="Combine the sections into one cohesive report with a brief intro and conclusion. Output markdown.",
        )
        body = "\n\n".join(ctx.state.completed)
        report = (await synth.run(f"Topic: {ctx.state.topic}\n\nSections:\n{body}")).output
        ctx.state.report = report
        print("  [Synthesize] combined report ready")
        return End(report)


# ── Build the graph once (structure is static; deps vary per run) ──────
_g = GraphBuilder(state_type=State, deps_type=Deps, output_type=str)


@_g.step
async def start(ctx: StepContext[State, Deps, str]) -> Plan:
    return Plan()


_g.add(_g.node(Plan), _g.node(Work), _g.node(Synthesize), _g.edge_from(_g.start_node).to(start))
report_graph = _g.build()


def demo(model, label):
    async def run_topic(topic: str):
        print(f"\nTopic: {topic}\n" + "=" * 60)
        state = State(topic=topic)
        report = await report_graph.run(state=state, deps=Deps(model=model))
        print("\n" + "-" * 60 + "\nFINAL REPORT:\n" + "-" * 60)
        print(report)

    asyncio.run(run_topic("Artificial Intelligence in Healthcare"))


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

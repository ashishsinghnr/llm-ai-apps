"""
Sample 5: Multi-Agent System — Agent Delegation (Pydantic AI)
=============================================================
Multiple specialized agents collaborate. Pydantic AI's idiom for this is
*agent delegation*: a coordinator agent exposes tools that, internally, call
other agents.

Architecture (delegation):
  ┌──────────────┐  research()  ┌────────────────┐
  │ Coordinator   │────────────▶ │ Research agent  │ (search + stats tools)
  │  (agent)      │  write_blog()└────────────────┘
  │               │────────────▶ ┌────────────────┐
  └──────────────┘               │ Writer agent    │ (markdown blog)
                                 └────────────────┘

Key concept — pass `usage=ctx.usage` when a tool calls a sub-agent so token
usage accumulates into the parent run (visible in `result.usage()`).

Run:
  python pydantic_ai_samples/05_multi_agent.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic_ai import Agent, RunContext


# --- Research agent's tools (canned "knowledge base") ---------------------
_KNOWLEDGE = {
    "agents": (
        "An AI agent is an autonomous system that uses an LLM to reason about which "
        "tools to call to achieve a goal. The ReAct pattern (Reason + Act) is most common."
    ),
    "pydantic": (
        "Pydantic AI is a Python agent framework from the Pydantic team. It is model-agnostic, "
        "type-safe (structured outputs via Pydantic), and emits OpenTelemetry traces via Logfire."
    ),
    "langchain": (
        "LangChain is an open-source framework for LLM apps providing chains, agents, memory, "
        "and tool use, with broad provider integrations."
    ),
}
_STATS = {
    "agents": "85% of enterprise AI projects plan to use agents by 2026 (Gartner).",
    "pydantic": "Pydantic is downloaded 300M+ times/month; Pydantic AI reached 2.0 in 2026.",
    "langchain": "100K+ developers; thousands of integrations.",
}


def demo(model, label):
    research_agent = Agent(
        model,
        instructions="Research specialist. Use your tools to gather knowledge AND statistics, then return a factual summary.",
    )

    @research_agent.tool_plain
    def search_knowledge(query: str) -> str:
        """Search an internal knowledge base for information on a topic."""
        for key, info in _KNOWLEDGE.items():
            if key in query.lower():
                return f"Status: OK\n{info}"
        return "Status: NO_RESULTS\nNext: try 'agents', 'pydantic', or 'langchain'."

    @research_agent.tool_plain
    def get_statistics(topic: str) -> str:
        """Get usage statistics and numbers about a technology topic."""
        for key, info in _STATS.items():
            if key in topic.lower():
                return f"Status: OK\n{info}"
        return "Status: NO_RESULTS\nNext: try 'agents', 'pydantic', or 'langchain'."

    writer_agent = Agent(
        model,
        instructions="Professional writer. Turn the research findings into a short, engaging blog post in markdown.",
    )

    coordinator = Agent(
        model,
        instructions=(
            "You coordinate a research-then-write workflow. First call `research` to gather facts, "
            "then call `write_blog` with the topic and those findings. Return the finished post."
        ),
    )

    @coordinator.tool
    async def research(ctx: RunContext[None], topic: str) -> str:
        """Delegate fact-gathering to the research agent."""
        print("  [coordinator → research agent]")
        result = await research_agent.run(f"Research: {topic}", usage=ctx.usage)
        return result.output

    @coordinator.tool
    async def write_blog(ctx: RunContext[None], topic: str, findings: str) -> str:
        """Delegate writing to the writer agent."""
        print("  [coordinator → writer agent]")
        result = await writer_agent.run(f"Topic: {topic}\n\nFindings:\n{findings}", usage=ctx.usage)
        return result.output

    request = "Write a blog post about what AI agents are and why they matter."
    print(f"Request: {request}\n" + "=" * 60)
    result = coordinator.run_sync(request)
    print("\nFINAL OUTPUT:\n" + "-" * 60)
    print(result.output)
    print("\n[accumulated usage across all agents]:", result.usage)


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

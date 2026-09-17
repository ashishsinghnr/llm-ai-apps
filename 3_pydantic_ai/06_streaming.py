"""
Sample 6: Streaming (Pydantic AI)
==================================
Instead of waiting for the whole response, stream tokens as they're produced.
Pydantic AI exposes streaming through an async context manager:

  async with agent.run_stream(prompt) as result:
      async for delta in result.stream_text(delta=True):
          print(delta, end="")

`delta=True` yields only the new text each step (incremental); the default
yields the cumulative text so far. This is an async sample — `run_both_providers`
runs the coroutine for each provider.

Run:
  python pydantic_ai_samples/06_streaming.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic_ai import Agent


async def demo(model, label):
    agent = Agent(model, instructions="You are a concise teacher. Answer in 3 short sentences.")

    print("Streaming response (token by token):\n" + "-" * 40)
    async with agent.run_stream("Explain what an LLM agent is and why tools matter.") as result:
        async for delta in result.stream_text(delta=True):
            print(delta, end="", flush=True)
    print("\n" + "-" * 40)
    print("[stream complete]")


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

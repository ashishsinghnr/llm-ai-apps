"""
Sample 3: Memory & Multi-Turn Chat (Pydantic AI)
=================================================
LLMs are stateless — each call is independent. To hold a conversation you must
feed prior turns back in. In Pydantic AI you do this with `message_history`:

  result = agent.run_sync(question, message_history=prior_messages)
  prior_messages = result.all_messages()   # carry forward for the next turn

`all_messages()` returns the full typed conversation (system + user + model
parts), which you pass straight into the next run. No special memory object
required.

Run:
  python pydantic_ai_samples/03_memory_chat.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic_ai import Agent


def demo(model, label):
    agent = Agent(model, instructions="You are a friendly assistant. Keep answers to one short sentence.")

    # A 3-turn conversation. Turns 2 and 3 depend on remembering turn 1.
    turns = [
        "My name is Ada and I love playing the violin.",
        "What instrument did I say I love?",
        "And what is my name?",
    ]

    history = []  # grows after each turn
    for q in turns:
        result = agent.run_sync(q, message_history=history)
        print(f"User: {q}")
        print(f"AI:   {result.output}\n")
        history = result.all_messages()  # carry the whole conversation forward

    print(f"[conversation length: {len(history)} messages]")


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

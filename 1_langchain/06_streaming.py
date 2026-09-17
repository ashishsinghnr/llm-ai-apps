"""
Sample 6: Streaming Responses
===============================
Demonstrates streaming LLM output token-by-token instead of waiting
for the full response. This improves perceived latency for users.

Teaches:
  - llm.stream() for real-time token output
  - Streaming through LCEL chains (prompt | llm | parser)
  - Collecting streamed chunks into a final result

Run with New Relic:
  NEW_RELIC_CONFIG_FILE=newrelic.ini newrelic-admin run-program python 06_streaming.py
"""

from config import get_openai_llm, run_with_retry, langfuse_config, flush_langfuse
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import newrelic.agent

llm = get_openai_llm(temperature=0.7)

_LF_TAGS = ["sample-06", "streaming", "openai"]


# ===========================================================================
# Step 1: Basic streaming — stream directly from the LLM
# ===========================================================================

def example_basic_stream(trace_cfg: dict):
    """Stream tokens directly from the LLM."""
    print("=" * 60)
    print("Example A: Basic LLM streaming")
    print("=" * 60)

    print("Response: ", end="", flush=True)
    for chunk in llm.stream(
        "Explain what streaming is in 2 sentences.", config=trace_cfg,
    ):
        print(chunk.content, end="", flush=True)
    print("\n")


# ===========================================================================
# Step 2: Streaming through an LCEL chain
# ===========================================================================

def example_chain_stream(trace_cfg: dict):
    """Stream through a prompt | llm | parser chain."""
    print("=" * 60)
    print("Example B: Streaming through an LCEL chain")
    print("=" * 60)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a concise teacher. Explain topics in 3-4 sentences."),
        ("human", "Explain {topic} in the context of {domain}."),
    ])

    chain = prompt | llm | StrOutputParser()

    print("Response: ", end="", flush=True)
    for token in chain.stream(
        {"topic": "backpropagation", "domain": "neural networks"},
        config=trace_cfg,
    ):
        print(token, end="", flush=True)
    print("\n")


# ===========================================================================
# Step 3: Collecting streamed output into a final string
# ===========================================================================

def example_collect_stream(trace_cfg: dict):
    """Stream tokens while also collecting the full response."""
    print("=" * 60)
    print("Example C: Stream + collect full response")
    print("=" * 60)

    prompt = ChatPromptTemplate.from_template(
        "Write a 4-line poem about {subject}."
    )
    chain = prompt | llm | StrOutputParser()

    collected = []
    print("Streaming: ", end="", flush=True)
    for token in chain.stream({"subject": "Python programming"}, config=trace_cfg):
        print(token, end="", flush=True)
        collected.append(token)
    print()

    full_response = "".join(collected)
    print(f"\nCollected length: {len(full_response)} characters")
    print(f"Word count: {len(full_response.split())}")


# ===========================================================================
# Step 4: Run all examples
# ===========================================================================

def safe_run(fn, trace_cfg: dict):
    run_with_retry(lambda: fn(trace_cfg))


app = newrelic.agent.register_application(timeout=30)

try:
    with newrelic.agent.BackgroundTask(app, name="streaming", group="LangChain"):

        trace_cfg = langfuse_config(tags=_LF_TAGS)

        safe_run(example_basic_stream, trace_cfg)
        safe_run(example_chain_stream, trace_cfg)
        safe_run(example_collect_stream, trace_cfg)

finally:
    flush_langfuse()
    newrelic.agent.shutdown_agent(timeout=10)

"""
Sample 1: Basic LLM Call with Prompt Templates
================================================
This is the simplest LangChain application. It teaches:
  - How to initialize a Chat Model (ChatOpenAI)
  - How to create reusable Prompt Templates
  - How to invoke the model and read the response

Run with New Relic:
  NEW_RELIC_CONFIG_FILE=newrelic.ini newrelic-admin run-program python 01_basic_llm.py
"""

from config import get_openai_llm, invoke_with_retry, langfuse_config, flush_langfuse
from langchain_core.prompts import ChatPromptTemplate

import newrelic.agent

llm = get_openai_llm(temperature=0.7)

# Tags surfaced on every Langfuse trace from this sample
_LF_TAGS = ["sample-01", "basic-llm", "openai"]


# Register with collector and create a transaction for this script
app = newrelic.agent.register_application(timeout=30)

try:
    with newrelic.agent.BackgroundTask(app, name="basic-llm-examples", group="LangChain"):

        trace_cfg = langfuse_config(tags=_LF_TAGS)

        # -------------------------------------------------------------------
        # Example A: Simple direct invocation
        # -------------------------------------------------------------------
        print("=" * 60)
        print("Example A: Direct LLM call")
        print("=" * 60)

        response = invoke_with_retry(
            llm, "What are the 3 key benefits of using LangChain?", config=trace_cfg,
        )
        if response:
            print(response.content)

        # -------------------------------------------------------------------
        # Example B: Using a Prompt Template (reusable & parameterized)
        # -------------------------------------------------------------------
        print("\n" + "=" * 60)
        print("Example B: Prompt Template")
        print("=" * 60)

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant who explains {topic} concepts in simple terms."),
            ("human", "{question}"),
        ])

        messages = prompt.invoke({
            "topic": "Python programming",
            "question": "What is a decorator and when should I use one?",
        })

        response = invoke_with_retry(llm, messages, config=trace_cfg)
        if response:
            print(response.content)

        # -------------------------------------------------------------------
        # Example C: Different prompt, same template pattern
        # -------------------------------------------------------------------
        print("\n" + "=" * 60)
        print("Example C: Reusing the template with different inputs")
        print("=" * 60)

        messages = prompt.invoke({
            "topic": "Machine Learning",
            "question": "Explain overfitting in one paragraph.",
        })

        response = invoke_with_retry(llm, messages, config=trace_cfg)
        if response:
            print(response.content)

finally:
    # Flush observability data — Langfuse first (sync HTTP), then New Relic
    flush_langfuse()
    newrelic.agent.shutdown_agent(timeout=10)

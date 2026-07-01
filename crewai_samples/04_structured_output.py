"""CrewAI Sample 04: Structured Output + Guardrail
==================================================
  - output_pydantic=Model  -> result.pydantic is a typed object
  - guardrail=fn           -> validate/transform before the result is accepted;
                              on (False, msg) the agent retries (guardrail_max_retries)

Run:
  python crewai_samples/04_structured_output.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process, TaskOutput
from pydantic import BaseModel

llm = get_crew_llm(temperature=0.2)


class Summary(BaseModel):
    title: str
    bullets: list[str]


def summarize_guardrail(output: "TaskOutput"):
    """Require 3-5 bullets; otherwise ask the agent to redo it."""
    obj = output.pydantic
    if obj is None or not (3 <= len(obj.bullets) <= 5):
        return (False, "Provide between 3 and 5 bullets.")
    return (True, output)


summarizer = Agent(
    role="Summarizer",
    goal="Produce a structured summary of {topic}",
    backstory="You output clean, well-scoped structured summaries.",
    llm=llm, verbose=True,
)

task = Task(
    description="Summarize {topic} as a title and 3-5 bullet points.",
    expected_output="A title and 3-5 bullets.",
    agent=summarizer,
    output_pydantic=Summary,
    guardrail=summarize_guardrail,
    guardrail_max_retries=2,
)

crew = Crew(agents=[summarizer], tasks=[task], process=Process.sequential, verbose=True)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "the CrewAI framework"})
    s = result.pydantic
    if s is None:
        print("No valid structured output produced (guardrail retries exhausted).")
        raise SystemExit(1)
    print("\n=== STRUCTURED ===\nTitle:", s.title)
    for b in s.bullets:
        print(" -", b)

"""CrewAI Sample 01: Basic Crew
================================
The smallest CrewAI program: one Agent, one Task, one Crew.

Concepts:
  - Agent(role/goal/backstory) — role-play prompt that shapes behavior
  - Task(description/expected_output) — what to do + what "done" looks like
  - Crew(agents, tasks, process) — the team + how it runs
  - crew.kickoff(inputs=...) — run it; {placeholders} fill from inputs
  - CrewOutput.raw — the final text result

Run (from repo root, venv-crewai active):
  python crewai_samples/01_basic_crew.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process

llm = get_crew_llm(temperature=0.3)

explainer = Agent(
    role="Technical Explainer",
    goal="Explain technical topics simply and accurately",
    backstory="A seasoned educator who turns jargon into plain English.",
    llm=llm,
    verbose=True,
)

explain_task = Task(
    description="Explain what {topic} is, in 3 short paragraphs, for a beginner.",
    expected_output="Three concise, beginner-friendly paragraphs.",
    agent=explainer,
)

crew = Crew(
    agents=[explainer],
    tasks=[explain_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "vector embeddings"})
    print("\n=== RESULT ===\n")
    print(result.raw)

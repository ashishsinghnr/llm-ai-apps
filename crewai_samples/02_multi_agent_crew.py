"""CrewAI Sample 02: Multi-Agent Crew
======================================
Two agents collaborating in a sequential process. The writer task receives the
researcher task's output via `context=[...]`.

Concepts:
  - Multiple agents in one crew
  - Task.context — feed an earlier task's output into a later task
  - CrewOutput.tasks_output — inspect each task's result

Run:
  python crewai_samples/02_multi_agent_crew.py
"""
from config import get_crew_llm
from crewai import Agent, Task, Crew, Process

llm = get_crew_llm(temperature=0.4)

researcher = Agent(
    role="Research Analyst",
    goal="Gather the key facts about {topic}",
    backstory="A meticulous analyst who collects accurate, relevant facts.",
    llm=llm, verbose=True,
)
writer = Agent(
    role="Content Writer",
    goal="Turn research notes into a tight summary",
    backstory="A clear writer who distills notes into prose.",
    llm=llm, verbose=True,
)

research_task = Task(
    description="List 5 key facts about {topic}.",
    expected_output="5 concise bullet points.",
    agent=researcher,
)
write_task = Task(
    description="Using the research, write a 1-paragraph summary of {topic}.",
    expected_output="One well-structured paragraph.",
    agent=writer,
    context=[research_task],
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "retrieval-augmented generation"})
    print("\n=== PER-TASK OUTPUTS ===")
    for i, t in enumerate(result.tasks_output, 1):
        print(f"\n--- Task {i} ---\n{t.raw}")
    print("\n=== FINAL ===\n", result.raw)

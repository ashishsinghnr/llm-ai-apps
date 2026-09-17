"""CrewAI Sample 03: Custom Tools
=================================
Two ways to give an agent a capability:
  (a) the @tool decorator (quick) — docstring becomes the tool description
  (b) a BaseTool subclass (structured) — explicit Pydantic args_schema + _run

Imports: pre-built tools come from `crewai_tools`; the primitives to BUILD
tools come from `crewai.tools`.

Run:
  python crewai_samples/03_custom_tools.py
"""
from typing import Type
from config import get_crew_llm
from tools import safe_eval
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool, BaseTool
from pydantic import BaseModel, Field

llm = get_crew_llm(temperature=0)


# (a) decorator style
@tool("Calculator")
def calculator(expression: str) -> str:
    """Evaluate a math expression like '2 ** 10' or 'sqrt(144)'."""
    try:
        return safe_eval(expression)
    except ValueError as e:
        return f"ERROR: {e}"


# (b) BaseTool style
class WordCountInput(BaseModel):
    text: str = Field(..., description="Text to analyze.")


class WordCounter(BaseTool):
    name: str = "Word Counter"
    description: str = "Count words and characters in a piece of text."
    args_schema: Type[BaseModel] = WordCountInput

    def _run(self, text: str) -> str:
        return f"words={len(text.split())} chars={len(text)}"


analyst = Agent(
    role="Quant Assistant",
    goal="Answer using the calculator and word counter tools",
    backstory="You always use tools for math and text stats; never guess.",
    llm=llm,
    tools=[calculator, WordCounter()],
    verbose=True,
)

task = Task(
    description=(
        "Compute 1547 * 23 + sqrt(625). Then count the words in this sentence: "
        "'CrewAI tools let agents act'."
    ),
    expected_output="The numeric result and the word/char counts.",
    agent=analyst,
)

crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential, verbose=True)

if __name__ == "__main__":
    print("\n=== RESULT ===\n", crew.kickoff().raw)

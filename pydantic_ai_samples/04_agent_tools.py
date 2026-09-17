"""
Sample 4: Agent with Tools (Pydantic AI)
=========================================
An Agent lets the LLM *decide* which tools to call and in what order — the
ReAct loop (reason → act → observe → repeat) is built in.

Key concepts:
  - `@agent.tool_plain` registers a function as a tool (no RunContext needed).
    The docstring + type hints become the schema the LLM reads.
  - Pydantic AI runs the tool-calling loop automatically until the model answers.

Tools here mirror LangChain sample 04: an AST-safe calculator, a clock, and a
text analyzer.

Run:
  python pydantic_ai_samples/04_agent_tools.py
"""

import ast
import math
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from config import setup_observability, run_both_providers, flush_observability

from pydantic_ai import Agent


# --- AST-safe math evaluation (no raw eval) -------------------------------
_SAFE_NAMES = {"sqrt": math.sqrt, "pow": pow, "abs": abs, "round": round}
_ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Call, ast.Name,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.USub, ast.UAdd,
)


def _safe_eval(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed expression element: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _SAFE_NAMES:
            raise ValueError(f"Unknown function: {node.id}")
    code = compile(tree, "<calc>", "eval")
    return str(eval(code, {"__builtins__": {}}, _SAFE_NAMES))  # noqa: S307


def demo(model, label):
    agent = Agent(
        model,
        instructions="You are a helpful assistant with tools. Use them when needed and show your reasoning.",
    )

    @agent.tool_plain
    def calculate(expression: str) -> str:
        """Evaluate a math expression. Examples: "2 + 2", "sqrt(144)", "2 ** 10"."""
        try:
            return f"Status: OK\nResult: {_safe_eval(expression)}"
        except Exception as e:  # noqa: BLE001
            return (
                f"Status: ERROR\nError: {e}\n"
                "Next: use operators (+, -, *, /, **) and sqrt(), pow(), abs(), round()."
            )

    @agent.tool_plain
    def get_current_time() -> str:
        """Return the current date and time. Use when asked what time or date it is."""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @agent.tool_plain
    def word_analyzer(text: str) -> str:
        """Return word count, character count, and sentence count for a piece of text."""
        words = len(text.split())
        chars = len(text)
        sentences = text.count(".") + text.count("!") + text.count("?")
        return f"Status: OK\nWords: {words}\nCharacters: {chars}\nSentences: {sentences}"

    questions = [
        "What is 1547 * 23 + sqrt(625)?",
        "What is today's date and time?",
        (
            "Analyze this text: 'Pydantic AI agents are powerful. They can use tools "
            "dynamically!' Then calculate the word count times 100."
        ),
    ]
    for q in questions:
        print(f"\nQ: {q}\n" + "-" * 40)
        print(agent.run_sync(q).output)


if __name__ == "__main__":
    setup_observability()
    try:
        run_both_providers(demo)
    finally:
        flush_observability()

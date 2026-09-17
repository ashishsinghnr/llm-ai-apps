"""Deterministic tool helpers shared across CrewAI examples."""
import ast
import math

_SAFE_NAMES = {"sqrt": math.sqrt, "pow": pow, "abs": abs, "round": round}
_ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Call, ast.Name,
    ast.Load,  # Name nodes carry a Load context that ast.walk visits (py3.11)
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.USub, ast.UAdd,
)


def safe_eval(expression: str) -> str:
    """Evaluate a math expression via AST validation (no raw eval)."""
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed element: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _SAFE_NAMES:
            raise ValueError(f"Unknown function: {node.id}")
    code = compile(tree, "<calc>", "eval")
    return str(eval(code, {"__builtins__": {}}, _SAFE_NAMES))  # noqa: S307

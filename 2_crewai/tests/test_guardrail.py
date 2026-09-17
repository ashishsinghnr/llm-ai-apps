# crewai_samples/tests/test_guardrail.py
import sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from pydantic import BaseModel

mod = importlib.import_module("04_structured_output")


class _Summary(BaseModel):
    title: str = "t"
    bullets: list[str] = []


class _FakeOutput:
    def __init__(self, bullets):
        self.pydantic = _Summary(bullets=bullets)


def test_guardrail_rejects_too_few_bullets():
    ok, _ = mod.summarize_guardrail(_FakeOutput(["a", "b"]))
    assert ok is False


def test_guardrail_rejects_too_many_bullets():
    ok, _ = mod.summarize_guardrail(_FakeOutput(["a", "b", "c", "d", "e", "f"]))
    assert ok is False


def test_guardrail_accepts_valid_count():
    ok, _ = mod.summarize_guardrail(_FakeOutput(["a", "b", "c"]))
    assert ok is True

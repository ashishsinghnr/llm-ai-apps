# crewai_samples/tests/test_tools.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from tools import safe_eval


def test_safe_eval_arithmetic():
    assert safe_eval("1547 * 23 + 2") == "35583"


def test_safe_eval_allows_whitelisted_funcs():
    assert safe_eval("sqrt(144)") == "12.0"


def test_safe_eval_rejects_attacks():
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('echo hi')")

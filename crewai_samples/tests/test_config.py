# crewai_samples/tests/test_config.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import get_crew_llm, get_crew_embedder


def test_llm_model_is_openai_prefixed():
    llm = get_crew_llm(model="gpt-5")
    assert llm.model == "openai/gpt-5"


def test_llm_provider_switch_only_changes_name():
    assert get_crew_llm(model="gemini-2.5-flash").model == "openai/gemini-2.5-flash"


def test_embedder_targets_proxy():
    cfg = get_crew_embedder()
    assert cfg["provider"] == "openai"
    assert cfg["config"]["model"] == "text-embedding-3-small"
    assert "api_base" in cfg["config"]  # api_base, not base_url (Task-1 spike)

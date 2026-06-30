# crewai_samples/tests/test_config.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import get_crew_llm, get_crew_embedder


def test_default_model_is_gpt5_via_proxy():
    # CrewAI 1.15.1 stores the suffix in .model and the prefix in .provider.
    llm = get_crew_llm()
    assert llm.model == "gpt-5"
    assert llm.provider == "openai"


def test_gpt5_temperature_is_not_forwarded():
    # gpt-5 rejects an explicit temperature; the guard must drop it (not pass 0.5).
    assert getattr(get_crew_llm(temperature=0.5), "temperature", None) != 0.5


def test_embedder_targets_proxy():
    cfg = get_crew_embedder()
    assert cfg["provider"] == "openai"
    assert cfg["config"]["model"] == "text-embedding-3-small"
    assert "api_base" in cfg["config"]  # api_base, not base_url (Task-1 spike)

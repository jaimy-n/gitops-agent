from gitops_agent.config import load_config


def test_defaults_when_env_unset(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("AGENT_MODEL", raising=False)

    config = load_config()

    assert config.ollama_base_url == "http://localhost:11434/v1"
    assert config.agent_model == "llama3.1"


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example.com/v1")
    monkeypatch.setenv("AGENT_MODEL", "qwen2.5-coder")

    config = load_config()

    assert config.ollama_base_url == "http://example.com/v1"
    assert config.agent_model == "qwen2.5-coder"

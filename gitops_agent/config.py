import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    ollama_base_url: str
    agent_model: str


def load_config() -> Config:
    return Config(
        ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        agent_model=os.environ.get("AGENT_MODEL", "llama3.1"),
    )

import re

_MUTATING_SHELL_PATTERN = re.compile(
    r"\b(apply|delete|create|patch|replace|scale|rollout|edit|cordon|drain|taint|push)\b"
    r"|label\s+.*--overwrite"
    r"|annotate\s+.*--overwrite",
    re.IGNORECASE,
)


def is_mutating_shell_command(command: str) -> bool:
    return bool(_MUTATING_SHELL_PATTERN.search(command))


def is_mutating_git_action(action: str) -> bool:
    return action.lower() == "push"


def confirm(description: str, prompt_fn=input) -> bool:
    answer = prompt_fn(f"{description}\nProceed? [y/N]: ")
    return answer.strip().lower() in {"y", "yes"}

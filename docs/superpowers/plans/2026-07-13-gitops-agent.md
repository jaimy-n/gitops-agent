# GitOps/Kubernetes/OpenShift Coding Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a terminal-based coding agent, specialized for GitOps/Kubernetes/OpenShift DevOps work, that runs against a local Ollama model using the OpenAI Agents SDK for the agent loop and tool-calling.

**Architecture:** A single `agents.Agent` (no multi-agent handoffs) with a flat toolset (shell exec, file I/O, dedicated git wrapper, dedicated Kubernetes API wrapper), driven by an interactive REPL (`agents.Runner.run_sync` + `agents.SQLiteSession` for cross-turn memory). The model backend is Ollama's OpenAI-compatible endpoint, wired in via `AsyncOpenAI(base_url=...)` + `OpenAIChatCompletionsModel`. A shared `safety` module classifies mutating vs. read-only actions and gates mutating ones behind a blocking `y/n` confirmation.

**Tech Stack:** Python >=3.10, `openai-agents` (import name `agents`), `kubernetes` (official K8s Python client), `GitPython` (import name `git`), `pytest` for tests.

## Global Constraints

- Model backend is Ollama only, reached via its OpenAI-compatible endpoint (`base_url=http://localhost:11434/v1` by default) — no other LLM providers in this version.
- Env vars: `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`), `AGENT_MODEL` (default `llama3.1`). No project config file.
- Kubernetes context comes from whatever kubeconfig is already active in the environment (`KUBECONFIG` / `~/.kube/config`) — never selected via a config file.
- Interface is an interactive CLI REPL only — no single-shot/scripting mode in this version.
- Mutating-action safety gate (exact rules):
  - `shell_exec`: command string matches verbs `apply|delete|create|patch|replace|scale|rollout|edit|cordon|drain|taint`, or `label`/`annotate` with `--overwrite`, or is a `git push` → mutating, gated. Everything else auto-runs.
  - Kubernetes API tool: `create`/`patch`/`delete`/`replace`-shaped calls → mutating, gated. `get`/`list` → auto-run.
  - Git tool: `push` → mutating, gated. All other git actions (`status`, `diff`, `add`, `commit`, `branch`, `checkout`, `pull`, `log`) → auto-run.
  - Gating = block on `y/n` confirmation before running; declining returns a "user declined" string as the tool result instead of raising.
- Package layout is fixed by the spec: `gitops_agent/{cli.py,agent.py,config.py,safety.py,tools/{shell.py,files.py,git_ops.py,k8s_ops.py}}`, tests under `tests/`.

---

### Task 1: Project scaffolding + config module

**Files:**
- Create: `pyproject.toml`
- Create: `gitops_agent/__init__.py`
- Create: `gitops_agent/config.py`
- Create: `.gitignore`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `gitops_agent.config.Config` (dataclass with fields `ollama_base_url: str`, `agent_model: str`) and `gitops_agent.config.load_config() -> Config`, used by Task 7 (`agent.py`).

- [ ] **Step 1: Create project scaffolding**

`pyproject.toml`:

```toml
[project]
name = "gitops-agent"
version = "0.1.0"
description = "GitOps/Kubernetes/OpenShift coding agent running on Ollama"
requires-python = ">=3.10"
dependencies = [
    "openai-agents>=0.7.0",
    "kubernetes>=30.1.0",
    "GitPython>=3.1.43",
]

[project.optional-dependencies]
dev = ["pytest>=8.0.0"]

[project.scripts]
gitops-agent = "gitops_agent.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["gitops_agent*"]
```

`gitops_agent/__init__.py`:

```python
__version__ = "0.1.0"
```

`.gitignore`:

```
__pycache__/
*.pyc
.venv/
*.egg-info/
*.db
```

- [ ] **Step 2: Write the failing test for config**

`tests/test_config.py`:

```python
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
```

- [ ] **Step 3: Install the project and verify the test fails**

Run: `pip install -e ".[dev]"` then `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.config'`

- [ ] **Step 4: Implement config.py**

`gitops_agent/config.py`:

```python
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
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (2 tests)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml gitops_agent/__init__.py gitops_agent/config.py .gitignore tests/test_config.py
git commit -m "feat: add project scaffolding and config module"
```

---

### Task 2: Safety gate module

**Files:**
- Create: `gitops_agent/safety.py`
- Test: `tests/test_safety.py`

**Interfaces:**
- Produces: `is_mutating_shell_command(command: str) -> bool`, `is_mutating_git_action(action: str) -> bool`, `confirm(description: str, prompt_fn=input) -> bool`. Consumed by Task 4 (`git_ops.py`), Task 5 (`k8s_ops.py`), Task 6 (`shell.py`).

- [ ] **Step 1: Write the failing tests**

`tests/test_safety.py`:

```python
import pytest

from gitops_agent.safety import (
    confirm,
    is_mutating_git_action,
    is_mutating_shell_command,
)


@pytest.mark.parametrize(
    "command",
    [
        "kubectl apply -f deployment.yaml",
        "kubectl delete pod my-pod",
        "oc rollout restart deployment/my-app",
        "kubectl scale deployment/my-app --replicas=3",
        "kubectl label pod my-pod env=prod --overwrite",
        "git push origin main",
        "kubectl drain node1",
        "kubectl cordon node1",
        "kubectl taint nodes node1 key=value:NoSchedule",
        "kubectl edit deployment/my-app",
        "kubectl create namespace demo",
        "kubectl replace -f deployment.yaml",
        "kubectl patch deployment/my-app -p '{}'",
    ],
)
def test_mutating_shell_commands_detected(command):
    assert is_mutating_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "kubectl get pods",
        "kubectl describe pod my-pod",
        "kubectl logs my-pod",
        "kubectl diff -f deployment.yaml",
        "git status",
        "git diff",
        "git log",
        "helm list",
    ],
)
def test_read_only_shell_commands_not_flagged(command):
    assert is_mutating_shell_command(command) is False


def test_git_push_is_mutating():
    assert is_mutating_git_action("push") is True


@pytest.mark.parametrize(
    "action", ["commit", "add", "branch", "checkout", "status", "diff", "log", "pull"]
)
def test_other_git_actions_not_mutating(action):
    assert is_mutating_git_action(action) is False


def test_confirm_accepts_yes():
    assert confirm("do the thing", prompt_fn=lambda _msg: "y") is True


def test_confirm_accepts_full_yes():
    assert confirm("do the thing", prompt_fn=lambda _msg: "yes") is True


def test_confirm_rejects_no():
    assert confirm("do the thing", prompt_fn=lambda _msg: "n") is False


def test_confirm_rejects_empty():
    assert confirm("do the thing", prompt_fn=lambda _msg: "") is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_safety.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.safety'`

- [ ] **Step 3: Implement safety.py**

`gitops_agent/safety.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_safety.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add gitops_agent/safety.py tests/test_safety.py
git commit -m "feat: add mutating-action safety gate"
```

---

### Task 3: File tools

**Files:**
- Create: `gitops_agent/tools/__init__.py`
- Create: `gitops_agent/tools/files.py`
- Test: `tests/test_files.py`

**Interfaces:**
- Produces: pure functions `read_file_impl(path: str) -> str`, `write_file_impl(path: str, content: str) -> str`, `edit_file_impl(path: str, find: str, replace: str) -> str`, `list_dir_impl(path: str = ".") -> str`, plus `agents.FunctionTool`-wrapped `read_file`, `write_file`, `edit_file`, `list_dir`. Consumed by Task 7 (`agent.py`).

- [ ] **Step 1: Write the failing tests**

`gitops_agent/tools/__init__.py`: (empty file)

`tests/test_files.py`:

```python
from gitops_agent.tools.files import (
    edit_file_impl,
    list_dir_impl,
    read_file_impl,
    write_file_impl,
)


def test_write_then_read_file(tmp_path):
    target = tmp_path / "sub" / "manifest.yaml"

    write_result = write_file_impl(str(target), "kind: Deployment\n")
    read_result = read_file_impl(str(target))

    assert "Wrote" in write_result
    assert read_result == "kind: Deployment\n"


def test_read_file_missing_returns_error_string(tmp_path):
    missing = tmp_path / "missing.yaml"

    result = read_file_impl(str(missing))

    assert "Error reading" in result


def test_edit_file_replaces_first_occurrence(tmp_path):
    target = tmp_path / "deployment.yaml"
    target.write_text("replicas: 1\nreplicas: 1\n", encoding="utf-8")

    result = edit_file_impl(str(target), "replicas: 1", "replicas: 3")

    assert "Edited" in result
    assert target.read_text(encoding="utf-8") == "replicas: 3\nreplicas: 1\n"


def test_edit_file_missing_text_returns_error(tmp_path):
    target = tmp_path / "deployment.yaml"
    target.write_text("replicas: 1\n", encoding="utf-8")

    result = edit_file_impl(str(target), "replicas: 9", "replicas: 3")

    assert "not found" in result


def test_list_dir_lists_entries(tmp_path):
    (tmp_path / "b.yaml").write_text("", encoding="utf-8")
    (tmp_path / "a.yaml").write_text("", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    result = list_dir_impl(str(tmp_path))

    assert result.splitlines() == ["a.yaml", "b.yaml", "subdir/"]


def test_list_dir_empty_directory(tmp_path):
    result = list_dir_impl(str(tmp_path))

    assert result == "(empty directory)"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_files.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.tools.files'`

- [ ] **Step 3: Implement files.py**

`gitops_agent/tools/files.py`:

```python
from pathlib import Path

from agents import function_tool


def read_file_impl(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return f"Error reading {path}: {exc}"


def write_file_impl(path: str, content: str) -> str:
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except OSError as exc:
        return f"Error writing {path}: {exc}"


def edit_file_impl(path: str, find: str, replace: str) -> str:
    try:
        target = Path(path)
        original = target.read_text(encoding="utf-8")
    except OSError as exc:
        return f"Error reading {path}: {exc}"

    if find not in original:
        return f"Error: text not found in {path}"

    updated = original.replace(find, replace, 1)
    target.write_text(updated, encoding="utf-8")
    return f"Edited {path}"


def list_dir_impl(path: str = ".") -> str:
    try:
        entries = sorted(
            p.name + ("/" if p.is_dir() else "") for p in Path(path).iterdir()
        )
    except OSError as exc:
        return f"Error listing {path}: {exc}"
    return "\n".join(entries) if entries else "(empty directory)"


@function_tool
def read_file(path: str) -> str:
    """Read and return the contents of a text file.

    Args:
        path: Path to the file to read.
    """
    return read_file_impl(path)


@function_tool
def write_file(path: str, content: str) -> str:
    """Write content to a file, creating parent directories if needed and overwriting any existing file.

    Args:
        path: Path to the file to write.
        content: Text content to write to the file.
    """
    return write_file_impl(path, content)


@function_tool
def edit_file(path: str, find: str, replace: str) -> str:
    """Replace the first occurrence of `find` with `replace` in a file.

    Args:
        path: Path to the file to edit.
        find: Exact text to search for.
        replace: Text to replace it with.
    """
    return edit_file_impl(path, find, replace)


@function_tool
def list_dir(path: str = ".") -> str:
    """List the immediate contents of a directory, one entry per line.

    Args:
        path: Directory to list. Defaults to the current directory.
    """
    return list_dir_impl(path)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_files.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add gitops_agent/tools/__init__.py gitops_agent/tools/files.py tests/test_files.py
git commit -m "feat: add file read/write/edit/list tools"
```

---

### Task 4: Git tool

**Files:**
- Create: `gitops_agent/tools/git_ops.py`
- Test: `tests/test_git_ops.py`

**Interfaces:**
- Consumes: `gitops_agent.safety.confirm`, `gitops_agent.safety.is_mutating_git_action` (Task 2).
- Produces: pure functions `git_status_impl`, `git_diff_impl(repo_path, staged=False)`, `git_add_impl(repo_path, paths)`, `git_commit_impl(repo_path, message)`, `git_branch_impl(repo_path, name="")`, `git_checkout_impl(repo_path, ref)`, `git_push_impl(repo_path, remote="origin", branch="")`, `git_pull_impl(repo_path, remote="origin", branch="")`, `git_log_impl(repo_path, max_count=10)`, plus `FunctionTool`-wrapped equivalents without the `_impl` suffix. Consumed by Task 7 (`agent.py`).

- [ ] **Step 1: Write the failing tests**

`tests/test_git_ops.py`:

```python
import git
import pytest

from gitops_agent.tools import git_ops


@pytest.fixture
def repo(tmp_path):
    repo_path = tmp_path / "repo"
    r = git.Repo.init(repo_path)
    (repo_path / "README.md").write_text("hello\n", encoding="utf-8")
    r.index.add(["README.md"])
    r.index.commit("initial commit")
    return repo_path


def test_git_status_clean(repo):
    assert git_ops.git_status_impl(str(repo)) == "clean"


def test_git_status_reports_untracked(repo):
    (repo / "new.txt").write_text("x", encoding="utf-8")

    result = git_ops.git_status_impl(str(repo))

    assert "untracked: new.txt" in result


def test_git_add_and_status_staged(repo):
    (repo / "new.txt").write_text("x", encoding="utf-8")

    git_ops.git_add_impl(str(repo), "new.txt")
    result = git_ops.git_status_impl(str(repo))

    assert "staged: new.txt" in result


def test_git_commit_creates_commit(repo):
    (repo / "new.txt").write_text("x", encoding="utf-8")
    git_ops.git_add_impl(str(repo), "new.txt")

    result = git_ops.git_commit_impl(str(repo), "add new.txt")

    assert "Committed" in result
    log = git_ops.git_log_impl(str(repo), max_count=1)
    assert "add new.txt" in log


def test_git_branch_lists_and_creates(repo):
    created = git_ops.git_branch_impl(str(repo), name="feature-x")
    listed = git_ops.git_branch_impl(str(repo))

    assert created == "Created branch feature-x"
    assert "feature-x" in listed


def test_git_checkout_switches_branch(repo):
    git_ops.git_branch_impl(str(repo), name="feature-x")

    result = git_ops.git_checkout_impl(str(repo), "feature-x")

    r = git.Repo(repo)
    assert result == "Checked out feature-x"
    assert r.active_branch.name == "feature-x"


def test_git_diff_shows_unstaged_change(repo):
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    result = git_ops.git_diff_impl(str(repo))

    assert "README.md" in result


def test_git_push_declines_without_confirmation(repo, monkeypatch):
    monkeypatch.setattr(git_ops, "confirm", lambda _msg: False)

    result = git_ops.git_push_impl(str(repo))

    assert result == "User declined: git push not executed."


def test_git_push_succeeds_to_local_bare_remote(tmp_path, repo, monkeypatch):
    monkeypatch.setattr(git_ops, "confirm", lambda _msg: True)
    remote_path = tmp_path / "remote.git"
    git.Repo.init(remote_path, bare=True)
    r = git.Repo(repo)
    r.create_remote("origin", str(remote_path))

    git_ops.git_push_impl(str(repo), remote="origin", branch=r.active_branch.name)

    remote_repo = git.Repo(remote_path)
    assert remote_repo.head.commit.hexsha == r.head.commit.hexsha


def test_git_pull_fetches_remote_changes(tmp_path, repo, monkeypatch):
    monkeypatch.setattr(git_ops, "confirm", lambda _msg: True)
    remote_path = tmp_path / "remote.git"
    git.Repo.init(remote_path, bare=True)
    r = git.Repo(repo)
    r.create_remote("origin", str(remote_path))
    git_ops.git_push_impl(str(repo), remote="origin", branch=r.active_branch.name)

    clone_path = tmp_path / "clone"
    cloned = git.Repo.clone_from(str(remote_path), clone_path)

    (repo / "second.txt").write_text("y", encoding="utf-8")
    git_ops.git_add_impl(str(repo), "second.txt")
    git_ops.git_commit_impl(str(repo), "second commit")
    git_ops.git_push_impl(str(repo), remote="origin", branch=r.active_branch.name)

    git_ops.git_pull_impl(str(clone_path), remote="origin", branch=cloned.active_branch.name)

    assert (clone_path / "second.txt").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_git_ops.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.tools.git_ops'`

- [ ] **Step 3: Implement git_ops.py**

`gitops_agent/tools/git_ops.py`:

```python
import git
from agents import function_tool

from gitops_agent.safety import confirm, is_mutating_git_action


def git_status_impl(repo_path: str) -> str:
    repo = git.Repo(repo_path)
    lines = []
    for item in repo.index.diff(None):
        lines.append(f"modified: {item.a_path}")
    for item in repo.index.diff("HEAD"):
        lines.append(f"staged: {item.a_path}")
    for path in repo.untracked_files:
        lines.append(f"untracked: {path}")
    return "\n".join(lines) if lines else "clean"


def git_diff_impl(repo_path: str, staged: bool = False) -> str:
    repo = git.Repo(repo_path)
    if staged:
        return repo.git.diff("--cached")
    return repo.git.diff()


def git_add_impl(repo_path: str, paths: str) -> str:
    repo = git.Repo(repo_path)
    path_list = paths.split()
    repo.index.add(path_list)
    return f"Staged: {', '.join(path_list)}"


def git_commit_impl(repo_path: str, message: str) -> str:
    repo = git.Repo(repo_path)
    commit = repo.index.commit(message)
    return f"Committed {commit.hexsha[:7]}: {message}"


def git_branch_impl(repo_path: str, name: str = "") -> str:
    repo = git.Repo(repo_path)
    if name:
        repo.create_head(name)
        return f"Created branch {name}"
    return "\n".join(head.name for head in repo.heads)


def git_checkout_impl(repo_path: str, ref: str) -> str:
    repo = git.Repo(repo_path)
    repo.git.checkout(ref)
    return f"Checked out {ref}"


def git_push_impl(repo_path: str, remote: str = "origin", branch: str = "") -> str:
    if is_mutating_git_action("push") and not confirm(f"git push to remote '{remote}'"):
        return "User declined: git push not executed."
    repo = git.Repo(repo_path)
    remote_obj = repo.remote(remote)
    branch_name = branch or repo.active_branch.name
    push_info = remote_obj.push(branch_name)
    return "\n".join(info.summary for info in push_info) or f"Pushed {branch_name} to {remote}"


def git_pull_impl(repo_path: str, remote: str = "origin", branch: str = "") -> str:
    repo = git.Repo(repo_path)
    remote_obj = repo.remote(remote)
    branch_name = branch or repo.active_branch.name
    remote_obj.pull(branch_name)
    return f"Pulled {branch_name} from {remote}"


def git_log_impl(repo_path: str, max_count: int = 10) -> str:
    repo = git.Repo(repo_path)
    commits = list(repo.iter_commits(max_count=max_count))
    return "\n".join(f"{c.hexsha[:7]} {c.summary}" for c in commits)


@function_tool
def git_status(repo_path: str) -> str:
    """Show working tree status: modified, staged, and untracked files.

    Args:
        repo_path: Path to the git repository.
    """
    return git_status_impl(repo_path)


@function_tool
def git_diff(repo_path: str, staged: bool = False) -> str:
    """Show the diff of unstaged (default) or staged changes.

    Args:
        repo_path: Path to the git repository.
        staged: If true, show staged changes instead of unstaged.
    """
    return git_diff_impl(repo_path, staged)


@function_tool
def git_add(repo_path: str, paths: str) -> str:
    """Stage one or more files for commit.

    Args:
        repo_path: Path to the git repository.
        paths: Space-separated list of file paths to stage.
    """
    return git_add_impl(repo_path, paths)


@function_tool
def git_commit(repo_path: str, message: str) -> str:
    """Commit currently staged changes.

    Args:
        repo_path: Path to the git repository.
        message: Commit message.
    """
    return git_commit_impl(repo_path, message)


@function_tool
def git_branch(repo_path: str, name: str = "") -> str:
    """List branches, or create a new branch if `name` is given.

    Args:
        repo_path: Path to the git repository.
        name: Name of the branch to create. Leave empty to list branches.
    """
    return git_branch_impl(repo_path, name)


@function_tool
def git_checkout(repo_path: str, ref: str) -> str:
    """Check out an existing branch or commit.

    Args:
        repo_path: Path to the git repository.
        ref: Branch name or commit to check out.
    """
    return git_checkout_impl(repo_path, ref)


@function_tool
def git_push(repo_path: str, remote: str = "origin", branch: str = "") -> str:
    """Push commits to a remote. Requires user confirmation (mutating).

    Args:
        repo_path: Path to the git repository.
        remote: Name of the remote to push to.
        branch: Branch to push. Defaults to the current branch.
    """
    return git_push_impl(repo_path, remote, branch)


@function_tool
def git_pull(repo_path: str, remote: str = "origin", branch: str = "") -> str:
    """Pull changes from a remote.

    Args:
        repo_path: Path to the git repository.
        remote: Name of the remote to pull from.
        branch: Branch to pull. Defaults to the current branch.
    """
    return git_pull_impl(repo_path, remote, branch)


@function_tool
def git_log(repo_path: str, max_count: int = 10) -> str:
    """Show recent commit history.

    Args:
        repo_path: Path to the git repository.
        max_count: Maximum number of commits to show.
    """
    return git_log_impl(repo_path, max_count)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_git_ops.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add gitops_agent/tools/git_ops.py tests/test_git_ops.py
git commit -m "feat: add dedicated git tool"
```

---

### Task 5: Kubernetes API tool

**Files:**
- Create: `gitops_agent/tools/k8s_ops.py`
- Test: `tests/test_k8s_ops.py`

**Interfaces:**
- Consumes: `gitops_agent.safety.confirm` (Task 2).
- Produces: pure functions `k8s_list_pods_impl(namespace="default")`, `k8s_get_pod_impl(name, namespace="default")`, `k8s_list_deployments_impl(namespace="default")`, `k8s_delete_pod_impl(name, namespace="default")`, `k8s_scale_deployment_impl(name, replicas, namespace="default")`, plus `FunctionTool`-wrapped equivalents without the `_impl` suffix, and module-level `_load_k8s_client()`. Consumed by Task 7 (`agent.py`).

- [ ] **Step 1: Write the failing tests**

`tests/test_k8s_ops.py`:

```python
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gitops_agent.tools import k8s_ops


def _pod(name, phase="Running", node="node-1"):
    return SimpleNamespace(
        metadata=SimpleNamespace(name=name),
        status=SimpleNamespace(phase=phase),
        spec=SimpleNamespace(node_name=node),
    )


def _deployment(name, ready, replicas):
    return SimpleNamespace(
        metadata=SimpleNamespace(name=name),
        status=SimpleNamespace(ready_replicas=ready),
        spec=SimpleNamespace(replicas=replicas),
    )


@pytest.fixture
def fake_clients(monkeypatch):
    core = MagicMock()
    apps = MagicMock()
    monkeypatch.setattr(k8s_ops, "_load_k8s_client", lambda: (core, apps))
    return core, apps


def test_list_pods_returns_names(fake_clients):
    core, _ = fake_clients
    core.list_namespaced_pod.return_value = SimpleNamespace(
        items=[_pod("web-1"), _pod("web-2")]
    )

    result = k8s_ops.k8s_list_pods_impl(namespace="demo")

    assert result == "web-1\nweb-2"
    core.list_namespaced_pod.assert_called_once_with("demo")


def test_list_pods_empty(fake_clients):
    core, _ = fake_clients
    core.list_namespaced_pod.return_value = SimpleNamespace(items=[])

    result = k8s_ops.k8s_list_pods_impl(namespace="demo")

    assert result == "(no pods)"


def test_get_pod_reports_phase_and_node(fake_clients):
    core, _ = fake_clients
    core.read_namespaced_pod.return_value = _pod("web-1", phase="Running", node="node-2")

    result = k8s_ops.k8s_get_pod_impl("web-1", namespace="demo")

    assert result == "web-1: phase=Running, node=node-2"


def test_list_deployments_reports_ready_counts(fake_clients):
    _, apps = fake_clients
    apps.list_namespaced_deployment.return_value = SimpleNamespace(
        items=[_deployment("api", 2, 3)]
    )

    result = k8s_ops.k8s_list_deployments_impl(namespace="demo")

    assert result == "api: 2/3 ready"


def test_delete_pod_declines_without_confirmation(fake_clients, monkeypatch):
    core, _ = fake_clients
    monkeypatch.setattr(k8s_ops, "confirm", lambda _msg: False)

    result = k8s_ops.k8s_delete_pod_impl("web-1", namespace="demo")

    assert result == "User declined: pod not deleted."
    core.delete_namespaced_pod.assert_not_called()


def test_delete_pod_deletes_when_confirmed(fake_clients, monkeypatch):
    core, _ = fake_clients
    monkeypatch.setattr(k8s_ops, "confirm", lambda _msg: True)

    result = k8s_ops.k8s_delete_pod_impl("web-1", namespace="demo")

    assert result == "Deleted pod web-1 in namespace demo"
    core.delete_namespaced_pod.assert_called_once_with("web-1", "demo")


def test_scale_deployment_declines_without_confirmation(fake_clients, monkeypatch):
    _, apps = fake_clients
    monkeypatch.setattr(k8s_ops, "confirm", lambda _msg: False)

    result = k8s_ops.k8s_scale_deployment_impl("api", 5, namespace="demo")

    assert result == "User declined: deployment not scaled."
    apps.patch_namespaced_deployment_scale.assert_not_called()


def test_scale_deployment_scales_when_confirmed(fake_clients, monkeypatch):
    _, apps = fake_clients
    monkeypatch.setattr(k8s_ops, "confirm", lambda _msg: True)

    result = k8s_ops.k8s_scale_deployment_impl("api", 5, namespace="demo")

    assert result == "Scaled deployment api to 5 replicas"
    apps.patch_namespaced_deployment_scale.assert_called_once_with(
        "api", "demo", {"spec": {"replicas": 5}}
    )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_k8s_ops.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.tools.k8s_ops'`

- [ ] **Step 3: Implement k8s_ops.py**

`gitops_agent/tools/k8s_ops.py`:

```python
from kubernetes import client, config
from agents import function_tool

from gitops_agent.safety import confirm


def _load_k8s_client():
    config.load_kube_config()
    return client.CoreV1Api(), client.AppsV1Api()


def k8s_list_pods_impl(namespace: str = "default") -> str:
    core, _ = _load_k8s_client()
    pods = core.list_namespaced_pod(namespace)
    names = [pod.metadata.name for pod in pods.items]
    return "\n".join(names) if names else "(no pods)"


def k8s_get_pod_impl(name: str, namespace: str = "default") -> str:
    core, _ = _load_k8s_client()
    pod = core.read_namespaced_pod(name, namespace)
    return f"{pod.metadata.name}: phase={pod.status.phase}, node={pod.spec.node_name}"


def k8s_list_deployments_impl(namespace: str = "default") -> str:
    _, apps = _load_k8s_client()
    deployments = apps.list_namespaced_deployment(namespace)
    lines = [
        f"{d.metadata.name}: {d.status.ready_replicas or 0}/{d.spec.replicas} ready"
        for d in deployments.items
    ]
    return "\n".join(lines) if lines else "(no deployments)"


def k8s_delete_pod_impl(name: str, namespace: str = "default") -> str:
    if not confirm(f"delete pod '{name}' in namespace '{namespace}'"):
        return "User declined: pod not deleted."
    core, _ = _load_k8s_client()
    core.delete_namespaced_pod(name, namespace)
    return f"Deleted pod {name} in namespace {namespace}"


def k8s_scale_deployment_impl(name: str, replicas: int, namespace: str = "default") -> str:
    if not confirm(
        f"scale deployment '{name}' in namespace '{namespace}' to {replicas} replicas"
    ):
        return "User declined: deployment not scaled."
    _, apps = _load_k8s_client()
    apps.patch_namespaced_deployment_scale(name, namespace, {"spec": {"replicas": replicas}})
    return f"Scaled deployment {name} to {replicas} replicas"


@function_tool
def k8s_list_pods(namespace: str = "default") -> str:
    """List pod names in a namespace.

    Args:
        namespace: Kubernetes namespace to list pods in.
    """
    return k8s_list_pods_impl(namespace)


@function_tool
def k8s_get_pod(name: str, namespace: str = "default") -> str:
    """Get the status phase and node of a single pod.

    Args:
        name: Pod name.
        namespace: Kubernetes namespace the pod is in.
    """
    return k8s_get_pod_impl(name, namespace)


@function_tool
def k8s_list_deployments(namespace: str = "default") -> str:
    """List deployment names and ready replica counts in a namespace.

    Args:
        namespace: Kubernetes namespace to list deployments in.
    """
    return k8s_list_deployments_impl(namespace)


@function_tool
def k8s_delete_pod(name: str, namespace: str = "default") -> str:
    """Delete a pod. Requires user confirmation (mutating).

    Args:
        name: Pod name to delete.
        namespace: Kubernetes namespace the pod is in.
    """
    return k8s_delete_pod_impl(name, namespace)


@function_tool
def k8s_scale_deployment(name: str, replicas: int, namespace: str = "default") -> str:
    """Scale a deployment to a given replica count. Requires user confirmation (mutating).

    Args:
        name: Deployment name.
        replicas: Target replica count.
        namespace: Kubernetes namespace the deployment is in.
    """
    return k8s_scale_deployment_impl(name, replicas, namespace)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_k8s_ops.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add gitops_agent/tools/k8s_ops.py tests/test_k8s_ops.py
git commit -m "feat: add dedicated kubernetes API tool"
```

---

### Task 6: Shell exec tool

**Files:**
- Create: `gitops_agent/tools/shell.py`
- Test: `tests/test_shell.py`

**Interfaces:**
- Consumes: `gitops_agent.safety.confirm`, `gitops_agent.safety.is_mutating_shell_command` (Task 2).
- Produces: `shell_exec_impl(command: str, timeout: int = 60) -> str` and `FunctionTool`-wrapped `shell_exec`. Consumed by Task 7 (`agent.py`).

- [ ] **Step 1: Write the failing tests**

`tests/test_shell.py`:

```python
import sys

from gitops_agent.tools import shell


def _make_script(tmp_path, code):
    script = tmp_path / "script.py"
    script.write_text(code, encoding="utf-8")
    return script


def _fail_confirm(_msg):
    raise AssertionError("confirm should not be called for read-only commands")


def test_read_only_command_runs_without_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "is_mutating_shell_command", lambda _cmd: False)
    monkeypatch.setattr(shell, "confirm", _fail_confirm)
    script = _make_script(tmp_path, "print('hello')")

    result = shell.shell_exec_impl(f'"{sys.executable}" "{script}"')

    assert "hello" in result
    assert "[exit code: 0]" in result


def test_mutating_command_runs_when_confirmed(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "is_mutating_shell_command", lambda _cmd: True)
    monkeypatch.setattr(shell, "confirm", lambda _msg: True)
    script = _make_script(tmp_path, "print('ran')")

    result = shell.shell_exec_impl(f'"{sys.executable}" "{script}"')

    assert "ran" in result


def test_mutating_command_skipped_when_declined(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "is_mutating_shell_command", lambda _cmd: True)
    monkeypatch.setattr(shell, "confirm", lambda _msg: False)
    script = _make_script(tmp_path, "print('ran')")

    result = shell.shell_exec_impl(f'"{sys.executable}" "{script}"')

    assert result == "User declined: command not executed."


def test_command_timeout_returns_error(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "is_mutating_shell_command", lambda _cmd: False)
    script = _make_script(tmp_path, "import time; time.sleep(5)")

    result = shell.shell_exec_impl(f'"{sys.executable}" "{script}"', timeout=1)

    assert "timed out" in result


def test_nonexistent_command_returns_nonzero_exit(monkeypatch):
    monkeypatch.setattr(shell, "is_mutating_shell_command", lambda _cmd: False)

    result = shell.shell_exec_impl("this-command-does-not-exist-xyz")

    assert "[exit code: 0]" not in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_shell.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.tools.shell'`

- [ ] **Step 3: Implement shell.py**

`gitops_agent/tools/shell.py`:

```python
import subprocess

from agents import function_tool

from gitops_agent.safety import confirm, is_mutating_shell_command

DEFAULT_TIMEOUT_SECONDS = 60


def shell_exec_impl(command: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> str:
    if is_mutating_shell_command(command):
        if not confirm(f"run mutating command: {command}"):
            return "User declined: command not executed."

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s"
    except OSError as exc:
        return f"Error running command: {exc}"

    output = result.stdout
    if result.stderr:
        output += f"\n[stderr]\n{result.stderr}"
    return f"{output}\n[exit code: {result.returncode}]"


@function_tool
def shell_exec(command: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> str:
    """Run a shell command (kubectl, oc, helm, kustomize, argocd, etc.) and return its output.
    Mutating commands (apply/delete/create/patch/replace/scale/rollout/edit/cordon/drain/
    taint, or git push) require user confirmation before running.

    Args:
        command: The full shell command to run.
        timeout: Max seconds to wait before killing the command.
    """
    return shell_exec_impl(command, timeout)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_shell.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add gitops_agent/tools/shell.py tests/test_shell.py
git commit -m "feat: add shell exec tool with mutating-command gate"
```

---

### Task 7: Agent assembly

**Files:**
- Create: `gitops_agent/agent.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `gitops_agent.config.load_config` (Task 1); `read_file, write_file, edit_file, list_dir` (Task 3); `git_status, git_diff, git_add, git_commit, git_branch, git_checkout, git_push, git_pull, git_log` (Task 4); `k8s_list_pods, k8s_get_pod, k8s_list_deployments, k8s_delete_pod, k8s_scale_deployment` (Task 5); `shell_exec` (Task 6).
- Produces: `build_agent() -> agents.Agent`, consumed by Task 8 (`cli.py`).

- [ ] **Step 1: Write the failing tests**

`tests/test_agent.py`:

```python
from gitops_agent.agent import build_agent

EXPECTED_TOOL_NAMES = {
    "read_file",
    "write_file",
    "edit_file",
    "list_dir",
    "git_status",
    "git_diff",
    "git_add",
    "git_commit",
    "git_branch",
    "git_checkout",
    "git_push",
    "git_pull",
    "git_log",
    "k8s_list_pods",
    "k8s_get_pod",
    "k8s_list_deployments",
    "k8s_delete_pod",
    "k8s_scale_deployment",
    "shell_exec",
}


def test_build_agent_registers_all_tools():
    agent = build_agent()

    tool_names = {tool.name for tool in agent.tools}

    assert tool_names == EXPECTED_TOOL_NAMES


def test_build_agent_uses_configured_model(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "custom-model")

    agent = build_agent()

    assert agent.model.model == "custom-model"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.agent'`

- [ ] **Step 3: Implement agent.py**

`gitops_agent/agent.py`:

```python
from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, set_tracing_disabled

from gitops_agent.config import load_config
from gitops_agent.tools.files import edit_file, list_dir, read_file, write_file
from gitops_agent.tools.git_ops import (
    git_add,
    git_branch,
    git_checkout,
    git_commit,
    git_diff,
    git_log,
    git_pull,
    git_push,
    git_status,
)
from gitops_agent.tools.k8s_ops import (
    k8s_delete_pod,
    k8s_get_pod,
    k8s_list_deployments,
    k8s_list_pods,
    k8s_scale_deployment,
)
from gitops_agent.tools.shell import shell_exec

INSTRUCTIONS = """\
You are an expert GitOps, Kubernetes, and OpenShift DevOps engineer.

You help the user manage cluster resources, edit manifests, Helm charts, and
Kustomize overlays, and operate a GitOps workflow (git + cluster reconciliation).

Rules:
- Prefer the dedicated Kubernetes API tools for plain resource reads/writes;
  use shell_exec for helm, kustomize, oc-specific, and argocd CLI operations.
- Prefer the dedicated git tools over shell_exec for git operations.
- Before any mutating action (kubectl apply/delete/patch/scale/rollout, git
  push, pod deletion, deployment scaling, etc.), briefly explain what you are
  about to do and why. The tool itself will ask the user to confirm - if the
  user declines, adjust your plan instead of retrying the same action.
- Be concise. Prefer showing exact commands/diffs over long explanations.
"""


def build_agent() -> Agent:
    settings = load_config()
    set_tracing_disabled(disabled=True)

    client = AsyncOpenAI(api_key="ollama", base_url=settings.ollama_base_url)
    model = OpenAIChatCompletionsModel(model=settings.agent_model, openai_client=client)

    return Agent(
        name="GitOps Agent",
        instructions=INSTRUCTIONS,
        model=model,
        tools=[
            read_file,
            write_file,
            edit_file,
            list_dir,
            git_status,
            git_diff,
            git_add,
            git_commit,
            git_branch,
            git_checkout,
            git_push,
            git_pull,
            git_log,
            k8s_list_pods,
            k8s_get_pod,
            k8s_list_deployments,
            k8s_delete_pod,
            k8s_scale_deployment,
            shell_exec,
        ],
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_agent.py -v`
Expected: PASS (both tests)

- [ ] **Step 5: Commit**

```bash
git add gitops_agent/agent.py tests/test_agent.py
git commit -m "feat: assemble GitOps agent with full toolset and Ollama backend"
```

---

### Task 8: REPL CLI

**Files:**
- Create: `gitops_agent/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `gitops_agent.agent.build_agent` (Task 7); `agents.Runner.run_sync`, `agents.SQLiteSession`.
- Produces: `repl(agent, session, input_fn=input, output_fn=print, run_fn=Runner.run_sync) -> None` and `main() -> None` (registered as the `gitops-agent` console script in `pyproject.toml`, Task 1).

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py`:

```python
from types import SimpleNamespace

from gitops_agent.cli import repl


def _make_input(responses):
    iterator = iter(responses)

    def input_fn(_prompt):
        return next(iterator)

    return input_fn


def test_repl_echoes_agent_response_and_exits_on_quit():
    outputs = []
    input_fn = _make_input(["hello", "quit"])

    def fake_run(agent, user_input, session):
        return SimpleNamespace(final_output=f"echo: {user_input}")

    repl(agent=None, session=None, input_fn=input_fn, output_fn=outputs.append, run_fn=fake_run)

    assert outputs[0] == "GitOps Agent ready. Type 'exit' or 'quit' to stop."
    assert outputs[1] == "echo: hello"


def test_repl_ignores_blank_input():
    outputs = []
    input_fn = _make_input(["", "exit"])
    calls = []

    def fake_run(agent, user_input, session):
        calls.append(user_input)
        return SimpleNamespace(final_output="unused")

    repl(agent=None, session=None, input_fn=input_fn, output_fn=outputs.append, run_fn=fake_run)

    assert calls == []


def test_repl_stops_on_eof():
    outputs = []

    def input_fn(_prompt):
        raise EOFError()

    def fake_run(agent, user_input, session):
        raise AssertionError("should not be called")

    repl(agent=None, session=None, input_fn=input_fn, output_fn=outputs.append, run_fn=fake_run)

    assert outputs[-1] == ""
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gitops_agent.cli'`

- [ ] **Step 3: Implement cli.py**

`gitops_agent/cli.py`:

```python
from agents import Runner, SQLiteSession

from gitops_agent.agent import build_agent

EXIT_COMMANDS = {"exit", "quit"}


def repl(agent, session, input_fn=input, output_fn=print, run_fn=Runner.run_sync) -> None:
    output_fn("GitOps Agent ready. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_input = input_fn("> ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            return

        if not user_input:
            continue
        if user_input.lower() in EXIT_COMMANDS:
            return

        result = run_fn(agent, user_input, session=session)
        output_fn(result.final_output)


def main() -> None:
    agent = build_agent()
    session = SQLiteSession("gitops-agent-session")
    repl(agent, session)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Run the full test suite**

Run: `pytest -v`
Expected: PASS (all tests across all modules)

- [ ] **Step 6: Commit**

```bash
git add gitops_agent/cli.py tests/test_cli.py
git commit -m "feat: add interactive REPL entrypoint"
```

---

## Manual Verification (post-plan, not part of automated tests)

Once all tasks are complete, manually verify against a real Ollama instance (out of scope for CI per the design spec):

1. `ollama pull llama3.1` (or the model set via `AGENT_MODEL`), then `ollama serve` if not already running.
2. `pip install -e ".[dev]"`
3. `gitops-agent`
4. Ask it a read-only question (e.g. "list pods in the default namespace") against a real or `kind`/`minikube` cluster and confirm it runs without prompting.
5. Ask it to do something mutating (e.g. "scale the api deployment to 2 replicas") and confirm the `y/n` gate appears and is honored on both `y` and `n`.

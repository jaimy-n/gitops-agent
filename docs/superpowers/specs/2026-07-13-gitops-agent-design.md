# GitOps/Kubernetes/OpenShift Coding Agent — Design

## Purpose

A terminal-based coding agent specialized for GitOps, Kubernetes, and OpenShift
DevOps work. Runs against a local Ollama model (no cloud LLM dependency),
built on the OpenAI Agents SDK for the agent loop / tool-calling
infrastructure rather than hand-rolling one.

## Architecture

- Single `Agent` (OpenAI Agents SDK, `openai-agents` package) with one flat
  toolset — no multi-agent handoffs. The task scope doesn't warrant the added
  complexity.
- `Runner` drives execution; a persistent `Session` (SQLite-backed) keeps
  conversation history across turns within one REPL run.
- Model backend: Ollama's OpenAI-compatible endpoint
  (`base_url=http://localhost:11434/v1`, dummy `api_key`), wired in as a
  custom model provider. Model name is configurable, default `llama3.1`.
- Interface: interactive CLI REPL only (no single-shot/scripting mode in this
  version — can be added later if needed).

## Tools

Four tool categories, each with a clear division of labor:

1. **shell_exec** — generic subprocess runner for `kubectl`, `oc`, `helm`,
   `kustomize`, `argocd` CLI, and anything else not covered by a dedicated
   tool. Captures stdout, stderr, exit code; enforces a timeout.
2. **File tools** — `read_file`, `write_file`, `edit_file` (find/replace),
   `list_dir`/glob, built on `pathlib`. For manifests, Helm charts, Kustomize
   overlays, Dockerfiles.
3. **Git tool (dedicated)** — wraps `GitPython` instead of shelling to `git`.
   Exposes structured actions: `status`, `diff`, `add`, `commit`, `branch`,
   `checkout`, `push`, `pull`, `log`.
4. **Kubernetes API tool (dedicated)** — wraps the official `kubernetes`
   Python client. Exposes structured `get`/`list`/`create`/`patch`/`delete`
   against cluster resources — avoids parsing `kubectl -o json` output.

**Division of labor:** the Kubernetes API tool handles plain resource CRUD;
`shell_exec` handles anything the API client can't do cleanly (helm releases,
`kustomize build`, `oc`-specific subcommands, `argocd` CLI).

## Safety Gate

A shared `safety.py` module classifies every tool action as mutating or
read-only before it runs:

- **shell_exec**: verb/regex match on the command
  (`apply|delete|create|patch|replace|scale|rollout|edit|cordon|drain|taint|
  label.*--overwrite`, plus `git push`) → mutating. Everything else
  (`get`, `describe`, `logs`, `diff`, etc.) → read-only, auto-run.
- **Kubernetes API tool**: any `create`/`patch`/`delete`/`replace` call →
  mutating. `get`/`list`/`watch` → read-only, auto-run.
- **Git tool**: `push` → mutating (touches shared/remote state). `commit`,
  `add`, `branch`, `checkout`, and other local-only ops → auto-run (local,
  reversible, no gate needed).

When a mutating action is about to run, the tool pauses, prints the exact
command/payload, and the REPL blocks on a `y/n` confirmation
(`input()`-based — synchronous, matches the REPL's single-threaded loop).
Declining returns a "user declined" string as the tool result so the agent
can adapt its plan rather than erroring out.

This is defense-in-depth: the system prompt also instructs the agent to
explain its intent before issuing mutating calls, but the gate does not rely
on the model complying — it is enforced in code regardless of what the model
decides to do.

**Known limitation, accepted as-is:** the `shell_exec` regex only recognizes
common kubectl-style verbs and `git push`. It does not catch every mutating
command a shell can run — notably `helm install/upgrade/uninstall/rollback`,
`argocd app sync`, and generic destructive shell (`rm -rf`, `git reset
--hard`, etc.) all run ungated. This was flagged during implementation
review; the decision was to document it as best-effort defense-in-depth
rather than widen the regex, since no regex over free-form shell text can be
exhaustive. The system prompt (`gitops_agent/agent.py`) tells the model this
explicitly and instructs it to treat any mutating/destructive command as
needing confirmation regardless of whether the code-level gate would catch
it.

## Configuration

No project config file. The agent uses whatever kubeconfig context is
already active in the environment (`KUBECONFIG` env var / `~/.kube/config`,
loaded via the `kubernetes` client's `load_kube_config()`), matching the
user's own shell — no separate cluster/namespace selection step.

Model backend configured via environment variables:

- `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`)
- `AGENT_MODEL` (default `llama3.1`)

## Package Layout

```
gitops_agent/
  cli.py        REPL entrypoint (argparse, session loop, console script `gitops-agent`)
  agent.py      Agent definition, system prompt, model provider wiring
  config.py     env var loading
  safety.py     mutating-action classifier + confirm() prompt
  tools/
    shell.py    shell_exec tool
    files.py    read/write/edit/list tools
    git_ops.py  GitPython-based tool
    k8s_ops.py  kubernetes-client-based tool
tests/          pytest: classifier unit tests, tool wrapper tests (mocked),
                REPL smoke test
pyproject.toml  deps: openai-agents, kubernetes, GitPython
```

## Error Handling

Tool exceptions are caught at the tool boundary and returned as a tool-output
string rather than propagating — keeps the REPL alive and lets the agent
react to the failure. `shell_exec` enforces a subprocess timeout.

## Testing

- Unit tests for the mutating-action classifier (`safety.py`) covering each
  regex/verb case.
- Unit tests for git and k8s tool wrappers using mocked `GitPython` /
  `kubernetes` client calls (no real cluster/repo required).
- A REPL smoke test that exercises the loop with a fake model response.
- Integration test against a real Ollama instance is out of scope for CI
  (environment-dependent) — manual verification only.

## Out of Scope (this version)

- Single-shot/scripting CLI mode (only REPL for now).
- Multi-agent handoffs/sub-agents.
- Project-level config file for explicit cluster/namespace/repo targeting.
- Non-Ollama model backends.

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
- The shell_exec confirmation gate only recognizes common kubectl-style verbs
  (apply/delete/create/patch/replace/scale/rollout/edit/cordon/drain/taint)
  and git push. It is best-effort, not a hard security boundary: commands
  like `helm install/upgrade/uninstall`, `argocd app sync`, or destructive
  shell (`rm -rf`, `git reset --hard`) run without a prompt. Treat every
  mutating or destructive command as if it needed confirmation, and ask the
  user explicitly before running one the gate might not catch.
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

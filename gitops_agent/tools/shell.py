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

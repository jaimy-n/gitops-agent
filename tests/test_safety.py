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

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

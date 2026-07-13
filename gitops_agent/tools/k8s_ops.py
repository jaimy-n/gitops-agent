from kubernetes import client, config
from agents import function_tool

from gitops_agent.safety import confirm


def _load_k8s_client():
    config.load_kube_config()
    return client.CoreV1Api(), client.AppsV1Api()


def k8s_list_pods_impl(namespace: str = "default") -> str:
    try:
        core, _ = _load_k8s_client()
        pods = core.list_namespaced_pod(namespace)
        names = [pod.metadata.name for pod in pods.items]
        return "\n".join(names) if names else "(no pods)"
    except Exception as exc:
        return f"Error running k8s list pods: {exc}"


def k8s_get_pod_impl(name: str, namespace: str = "default") -> str:
    try:
        core, _ = _load_k8s_client()
        pod = core.read_namespaced_pod(name, namespace)
        return f"{pod.metadata.name}: phase={pod.status.phase}, node={pod.spec.node_name}"
    except Exception as exc:
        return f"Error running k8s get pod: {exc}"


def k8s_list_deployments_impl(namespace: str = "default") -> str:
    try:
        _, apps = _load_k8s_client()
        deployments = apps.list_namespaced_deployment(namespace)
        lines = [
            f"{d.metadata.name}: {d.status.ready_replicas or 0}/{d.spec.replicas} ready"
            for d in deployments.items
        ]
        return "\n".join(lines) if lines else "(no deployments)"
    except Exception as exc:
        return f"Error running k8s list deployments: {exc}"


def k8s_delete_pod_impl(name: str, namespace: str = "default") -> str:
    if not confirm(f"delete pod '{name}' in namespace '{namespace}'"):
        return "User declined: pod not deleted."
    try:
        core, _ = _load_k8s_client()
        core.delete_namespaced_pod(name, namespace)
        return f"Deleted pod {name} in namespace {namespace}"
    except Exception as exc:
        return f"Error running k8s delete pod: {exc}"


def k8s_scale_deployment_impl(name: str, replicas: int, namespace: str = "default") -> str:
    if not confirm(
        f"scale deployment '{name}' in namespace '{namespace}' to {replicas} replicas"
    ):
        return "User declined: deployment not scaled."
    try:
        _, apps = _load_k8s_client()
        apps.patch_namespaced_deployment_scale(name, namespace, {"spec": {"replicas": replicas}})
        return f"Scaled deployment {name} to {replicas} replicas"
    except Exception as exc:
        return f"Error running k8s scale deployment: {exc}"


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

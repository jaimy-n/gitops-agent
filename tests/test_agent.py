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

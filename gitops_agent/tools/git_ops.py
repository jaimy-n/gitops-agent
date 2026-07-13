import git
from agents import function_tool

from gitops_agent.safety import confirm, is_mutating_git_action


def git_status_impl(repo_path: str) -> str:
    try:
        repo = git.Repo(repo_path)
        lines = []
        for item in repo.index.diff(None):
            lines.append(f"modified: {item.a_path}")
        for item in repo.index.diff("HEAD"):
            lines.append(f"staged: {item.a_path}")
        for path in repo.untracked_files:
            lines.append(f"untracked: {path}")
        return "\n".join(lines) if lines else "clean"
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git status: {exc}"


def git_diff_impl(repo_path: str, staged: bool = False) -> str:
    try:
        repo = git.Repo(repo_path)
        if staged:
            return repo.git.diff("--cached")
        return repo.git.diff()
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git diff: {exc}"


def git_add_impl(repo_path: str, paths: str) -> str:
    try:
        repo = git.Repo(repo_path)
        path_list = paths.split()
        repo.index.add(path_list)
        return f"Staged: {', '.join(path_list)}"
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git add: {exc}"


def git_commit_impl(repo_path: str, message: str) -> str:
    try:
        repo = git.Repo(repo_path)
        commit = repo.index.commit(message)
        return f"Committed {commit.hexsha[:7]}: {message}"
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git commit: {exc}"


def git_branch_impl(repo_path: str, name: str = "") -> str:
    try:
        repo = git.Repo(repo_path)
        if name:
            repo.create_head(name)
            return f"Created branch {name}"
        return "\n".join(head.name for head in repo.heads)
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git branch: {exc}"


def git_checkout_impl(repo_path: str, ref: str) -> str:
    try:
        repo = git.Repo(repo_path)
        repo.git.checkout(ref)
        return f"Checked out {ref}"
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git checkout: {exc}"


def git_push_impl(repo_path: str, remote: str = "origin", branch: str = "") -> str:
    if is_mutating_git_action("push") and not confirm(f"git push to remote '{remote}'"):
        return "User declined: git push not executed."
    try:
        repo = git.Repo(repo_path)
        remote_obj = repo.remote(remote)
        branch_name = branch or repo.active_branch.name
        push_info = remote_obj.push(branch_name)
        return "\n".join(info.summary for info in push_info) or f"Pushed {branch_name} to {remote}"
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git push: {exc}"


def git_pull_impl(repo_path: str, remote: str = "origin", branch: str = "") -> str:
    try:
        repo = git.Repo(repo_path)
        remote_obj = repo.remote(remote)
        branch_name = branch or repo.active_branch.name
        remote_obj.pull(branch_name)
        return f"Pulled {branch_name} from {remote}"
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git pull: {exc}"


def git_log_impl(repo_path: str, max_count: int = 10) -> str:
    try:
        repo = git.Repo(repo_path)
        commits = list(repo.iter_commits(max_count=max_count))
        return "\n".join(f"{c.hexsha[:7]} {c.summary}" for c in commits)
    except (git.GitError, OSError, ValueError) as exc:
        return f"Error running git log: {exc}"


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

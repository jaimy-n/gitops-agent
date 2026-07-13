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


def test_git_status_on_non_repo_returns_error_string(tmp_path):
    not_a_repo = tmp_path / "not_a_repo"
    not_a_repo.mkdir()

    result = git_ops.git_status_impl(str(not_a_repo))

    assert result.startswith("Error")


def test_git_checkout_nonexistent_ref_returns_error_string(repo):
    result = git_ops.git_checkout_impl(str(repo), "this-branch-does-not-exist")

    assert result.startswith("Error")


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

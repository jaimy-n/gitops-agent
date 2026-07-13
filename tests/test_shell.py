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

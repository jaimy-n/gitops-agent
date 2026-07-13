import os
import stat

from gitops_agent.tools.files import (
    edit_file_impl,
    list_dir_impl,
    read_file_impl,
    write_file_impl,
)


def test_write_then_read_file(tmp_path):
    target = tmp_path / "sub" / "manifest.yaml"

    write_result = write_file_impl(str(target), "kind: Deployment\n")
    read_result = read_file_impl(str(target))

    assert "Wrote" in write_result
    assert read_result == "kind: Deployment\n"


def test_read_file_missing_returns_error_string(tmp_path):
    missing = tmp_path / "missing.yaml"

    result = read_file_impl(str(missing))

    assert "Error reading" in result


def test_edit_file_replaces_first_occurrence(tmp_path):
    target = tmp_path / "deployment.yaml"
    target.write_text("replicas: 1\nreplicas: 1\n", encoding="utf-8")

    result = edit_file_impl(str(target), "replicas: 1", "replicas: 3")

    assert "Edited" in result
    assert target.read_text(encoding="utf-8") == "replicas: 3\nreplicas: 1\n"


def test_edit_file_missing_text_returns_error(tmp_path):
    target = tmp_path / "deployment.yaml"
    target.write_text("replicas: 1\n", encoding="utf-8")

    result = edit_file_impl(str(target), "replicas: 9", "replicas: 3")

    assert "not found" in result


def test_list_dir_lists_entries(tmp_path):
    (tmp_path / "b.yaml").write_text("", encoding="utf-8")
    (tmp_path / "a.yaml").write_text("", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    result = list_dir_impl(str(tmp_path))

    assert result.splitlines() == ["a.yaml", "b.yaml", "subdir/"]


def test_list_dir_empty_directory(tmp_path):
    result = list_dir_impl(str(tmp_path))

    assert result == "(empty directory)"


def test_edit_file_write_error_returns_error_string(tmp_path):
    target = tmp_path / "readonly.yaml"
    target.write_text("replicas: 1\n", encoding="utf-8")

    # Make file read-only to force write_text to raise PermissionError
    os.chmod(str(target), stat.S_IREAD)

    try:
        result = edit_file_impl(str(target), "replicas: 1", "replicas: 3")

        # Verify the error is returned as a string, not raised
        assert "Error writing" in result
    finally:
        # Restore write permissions so tmp_path cleanup works
        os.chmod(str(target), stat.S_IWRITE | stat.S_IREAD)

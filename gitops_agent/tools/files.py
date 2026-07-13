from pathlib import Path

from agents import function_tool


def read_file_impl(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return f"Error reading {path}: {exc}"


def write_file_impl(path: str, content: str) -> str:
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except OSError as exc:
        return f"Error writing {path}: {exc}"


def edit_file_impl(path: str, find: str, replace: str) -> str:
    try:
        target = Path(path)
        original = target.read_text(encoding="utf-8")
    except OSError as exc:
        return f"Error reading {path}: {exc}"

    if find not in original:
        return f"Error: text not found in {path}"

    updated = original.replace(find, replace, 1)
    try:
        target.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return f"Error writing {path}: {exc}"
    return f"Edited {path}"


def list_dir_impl(path: str = ".") -> str:
    try:
        entries = sorted(
            p.name + ("/" if p.is_dir() else "") for p in Path(path).iterdir()
        )
    except OSError as exc:
        return f"Error listing {path}: {exc}"
    return "\n".join(entries) if entries else "(empty directory)"


@function_tool
def read_file(path: str) -> str:
    """Read and return the contents of a text file.

    Args:
        path: Path to the file to read.
    """
    return read_file_impl(path)


@function_tool
def write_file(path: str, content: str) -> str:
    """Write content to a file, creating parent directories if needed and overwriting any existing file.

    Args:
        path: Path to the file to write.
        content: Text content to write to the file.
    """
    return write_file_impl(path, content)


@function_tool
def edit_file(path: str, find: str, replace: str) -> str:
    """Replace the first occurrence of `find` with `replace` in a file.

    Args:
        path: Path to the file to edit.
        find: Exact text to search for.
        replace: Text to replace it with.
    """
    return edit_file_impl(path, find, replace)


@function_tool
def list_dir(path: str = ".") -> str:
    """List the immediate contents of a directory, one entry per line.

    Args:
        path: Directory to list. Defaults to the current directory.
    """
    return list_dir_impl(path)

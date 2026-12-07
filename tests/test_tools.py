from pathlib import Path

import pytest

from mini_harness.tools import ToolContext, ToolError, build_tool_registry


def context(tmp_path: Path) -> ToolContext:
    return ToolContext(workspace=tmp_path)


def test_path_escape_is_blocked(tmp_path: Path) -> None:
    registry = build_tool_registry()
    with pytest.raises(ToolError, match="escapes workspace"):
        registry.execute("read_file", {"path": "../outside.txt"}, context(tmp_path))


def test_write_read_and_replace(tmp_path: Path) -> None:
    registry = build_tool_registry()
    ctx = context(tmp_path)

    registry.execute(
        "write_file",
        {"path": "notes.txt", "content": "hello model"},
        ctx,
    )
    assert registry.execute("read_file", {"path": "notes.txt"}, ctx) == "hello model"

    registry.execute(
        "replace_text",
        {"path": "notes.txt", "old": "model", "new": "harness"},
        ctx,
    )
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "hello harness"


def test_dangerous_command_requires_confirmation(tmp_path: Path) -> None:
    registry = build_tool_registry()
    with pytest.raises(ToolError, match="Blocked dangerous command"):
        registry.execute(
            "run_command",
            {"command": "git push origin main"},
            context(tmp_path),
        )


def test_list_files_hides_common_dependency_directories(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('ok')", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.js").write_text("no", encoding="utf-8")
    (tmp_path / ".mini_harness" / "traces").mkdir(parents=True)
    (tmp_path / ".mini_harness" / "traces" / "run.jsonl").write_text(
        "{}\n",
        encoding="utf-8",
    )

    output = build_tool_registry().execute(
        "list_files",
        {"path": ".", "max_depth": 3},
        context(tmp_path),
    )
    assert "src/app.py" in output
    assert "node_modules" not in output
    assert ".mini_harness" not in output

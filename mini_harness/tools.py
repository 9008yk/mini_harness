"""Tool definitions and the execution boundary for the harness."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class ToolError(RuntimeError):
    """Raised when a tool call is invalid, unsafe, or fails."""

# 工具上下文:保存本次工具的执行环境
@dataclass
class ToolContext:
    workspace: Path
    confirm: Callable[[str], bool] | None = None
    max_output_chars: int = 20000

# 工具定义: 保存工具的元数据和执行函数
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], str]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# 工具注册表,等会下面的6个工具都会被注册到这个ToolRegistry对象中
class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool: {name}")
        if not isinstance(arguments, dict):
            raise ToolError(f"arguments for {name} must be an object")

        required = tool.parameters.get("required", [])
        for key in required:
            if key not in arguments:
                raise ToolError(f"{name} is missing required argument: {key}")

        result = tool.handler(arguments, context)
        if not isinstance(result, str):
            result = str(result)
        if len(result) > context.max_output_chars:
            result = result[: context.max_output_chars] + "\n[output truncated]"
        return result


# 工具辅助方法: 解析路径,这个方法的主要目的是防止工作区越界访问
def _resolve_path(workspace: Path, value: str | Path) -> Path:
    root = workspace.resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ToolError(f"path escapes workspace: {value}") from exc
    return resolved

# 工具辅助方法: 读取文本文件
def _read_text(path: Path) -> str:
    if not path.exists():
        raise ToolError(f"file does not exist: {path}")
    if not path.is_file():
        raise ToolError(f"not a file: {path}")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"file is not valid UTF-8 text: {path}") from exc

# 工具辅助常量: 跳过这些目录,因为它们通常不是用户关心的
_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    ".mini_harness",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
}


""" 下面是6个默认工具的实现 """
# 1. list_files
def _list_files(args: dict[str, Any], context: ToolContext) -> str:
    root = _resolve_path(context.workspace, args.get("path", "."))
    if not root.exists():
        raise ToolError(f"path does not exist: {root}")
    if root.is_file():
        return root.relative_to(context.workspace.resolve()).as_posix()

    try:
        max_depth = int(args.get("max_depth", 2))
    except (TypeError, ValueError) as exc:
        raise ToolError("max_depth must be an integer") from exc
    max_depth = max(0, min(max_depth, 6))

    workspace = context.workspace.resolve()
    lines: list[str] = []
    for current, dirs, files in os.walk(root):
        current_path = Path(current)
        relative_current = current_path.relative_to(root)
        depth = len(relative_current.parts)
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)

        if depth < max_depth:
            for directory in dirs:
                path = current_path / directory
                lines.append(f"{path.relative_to(workspace).as_posix()}/")
        elif depth >= max_depth:
            dirs[:] = []

        for filename in sorted(files):
            lines.append((current_path / filename).relative_to(workspace).as_posix())
        if len(lines) >= 300:
            lines = lines[:300]
            lines.append("[list truncated]")
            break

    return "\n".join(lines) if lines else "[empty]"

# 2. read_file
def _read_file(args: dict[str, Any], context: ToolContext) -> str:
    path = _resolve_path(context.workspace, args["path"])
    text = _read_text(path)
    try:
        max_chars = int(args.get("max_chars", 12000))
    except (TypeError, ValueError) as exc:
        raise ToolError("max_chars must be an integer") from exc
    max_chars = max(1000, min(max_chars, 50000))
    if len(text) > max_chars:
        return text[:max_chars] + "\n[file truncated]"
    return text

# 3. search_text
def _search_text(args: dict[str, Any], context: ToolContext) -> str:
    pattern = args["pattern"]
    if not isinstance(pattern, str) or not pattern:
        raise ToolError("pattern must be a non-empty string")
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid regular expression: {exc}") from exc

    root = _resolve_path(context.workspace, args.get("path", "."))
    if not root.exists():
        raise ToolError(f"path does not exist: {root}")
    if root.is_file():
        candidates = [root]
    else:
        candidates = [
            path
            for path in root.rglob("*")
            if path.is_file()
            and not any(part in _SKIP_DIRS for part in path.parts)
        ]

    matches: list[str] = []
    for path in sorted(candidates):
        try:
            text = _read_text(path)
        except ToolError:
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                relative = path.relative_to(context.workspace.resolve())
                matches.append(f"{relative.as_posix()}:{line_number}: {line[:300]}")
                if len(matches) >= 100:
                    matches.append("[search truncated]")
                    return "\n".join(matches)

    return "\n".join(matches) if matches else "[no matches]"

# 4. write_file
def _write_file(args: dict[str, Any], context: ToolContext) -> str:
    path = _resolve_path(context.workspace, args["path"])
    if path == context.workspace.resolve():
        raise ToolError("cannot write to the workspace directory itself")
    content = args["content"]
    if not isinstance(content, str):
        raise ToolError("content must be a string")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    relative = path.relative_to(context.workspace.resolve()).as_posix()
    return f"wrote {len(content)} characters to {relative}"

# 5. replace_text
def _replace_text(args: dict[str, Any], context: ToolContext) -> str:
    path = _resolve_path(context.workspace, args["path"])
    old = args["old"]
    new = args["new"]
    if not isinstance(old, str) or not old:
        raise ToolError("old must be a non-empty string")
    if not isinstance(new, str):
        raise ToolError("new must be a string")
    try:
        count = int(args.get("count", 1))
    except (TypeError, ValueError) as exc:
        raise ToolError("count must be an integer") from exc
    if count < 1:
        raise ToolError("count must be at least 1")

    text = _read_text(path)
    if old not in text:
        raise ToolError("old text was not found in the file")
    replaced = min(count, text.count(old))
    updated = text.replace(old, new, replaced)
    path.write_text(updated, encoding="utf-8")
    return f"replaced {replaced} occurrence(s) in {path.name}"

# 工具辅助常量: 危险命令模式
_DANGEROUS_COMMANDS = [
    ("recursive delete", r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\b"),
    ("recursive delete", r"\brm\s+-[a-z]*f[a-z]*r[a-z]*\b"),
    ("remove item", r"\bRemove-Item\b"),
    ("recursive delete", r"\bdel\s+(?:/[a-z]\s+)*[/\\]s\b"),
    ("format disk", r"\bformat\s+[a-z]:"),
    ("shutdown", r"\bshutdown\b"),
    ("reboot", r"\breboot\b"),
    ("git push", r"\bgit\s+push\b"),
    ("git hard reset", r"\bgit\s+reset\s+--hard\b"),
    ("git clean", r"\bgit\s+clean\b"),
    ("network download", r"\b(?:curl|wget)\b"),
    ("powershell download", r"\bInvoke-WebRequest\b|\biwr\b"),
    ("encoded powershell", r"\bpowershell(?:\.exe)?\s+.*-enc\b"),
]

# 工具辅助方法: 检查命令是否危险
def _dangerous_reason(command: str) -> str | None:
    for reason, pattern in _DANGEROUS_COMMANDS:
        if re.search(pattern, command, flags=re.IGNORECASE):
            return reason
    return None

# 6. run_command
def _run_command(args: dict[str, Any], context: ToolContext) -> str:
    command = args["command"]
    if not isinstance(command, str) or not command.strip():
        raise ToolError("command must be a non-empty string")

    reason = _dangerous_reason(command)
    if reason:
        message = f"Blocked dangerous command ({reason}): {command}"
        if context.confirm is None or not context.confirm(message):
            raise ToolError(message + " Explicit confirmation is required.")

    try:
        timeout = int(args.get("timeout", 60))
    except (TypeError, ValueError) as exc:
        raise ToolError("timeout must be an integer") from exc
    timeout = max(1, min(timeout, 300))

    try:
        process = subprocess.run(
            command,
            cwd=context.workspace.resolve(),
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"command timed out after {timeout} seconds") from exc

    parts = [f"exit_code={process.returncode}"]
    if process.stdout:
        parts.append(f"stdout:\n{process.stdout}")
    if process.stderr:
        parts.append(f"stderr:\n{process.stderr}")
    return "\n".join(parts)







""" 定义六个工具的 JSON Schema 和对应 handler。 """
def build_default_tools() -> list[Tool]:
    string_schema = {"type": "string"}
    return [
        Tool(
            name="list_files",
            description="List files under the workspace. Paths are workspace-relative.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {**string_schema, "default": "."},
                    "max_depth": {"type": "integer", "default": 2},
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=_list_files,
        ),
        Tool(
            name="read_file",
            description="Read a UTF-8 text file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": string_schema,
                    "max_chars": {"type": "integer", "default": 12000},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=_read_file,
        ),
        Tool(
            name="search_text",
            description="Search text files with a regular expression.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": string_schema,
                    "path": {**string_schema, "default": "."},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
            handler=_search_text,
        ),
        Tool(
            name="write_file",
            description="Create or overwrite a UTF-8 text file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": string_schema,
                    "content": string_schema,
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=_write_file,
        ),
        Tool(
            name="replace_text",
            description="Replace exact text in an existing file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": string_schema,
                    "old": string_schema,
                    "new": string_schema,
                    "count": {"type": "integer", "default": 1},
                },
                "required": ["path", "old", "new"],
                "additionalProperties": False,
            },
            handler=_replace_text,
        ),
        Tool(
            name="run_command",
            description=(
                "Run a shell command in the workspace. Dangerous commands require "
                "explicit confirmation. Use this to run tests or inspect code."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": string_schema,
                    "timeout": {"type": "integer", "default": 60},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            handler=_run_command,
        ),
    ]




""" 把它们装入 ToolRegistry """
def build_tool_registry() -> ToolRegistry:
    return ToolRegistry(build_default_tools())

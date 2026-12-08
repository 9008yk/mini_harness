"""Deterministic checks used by the evaluation runner."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class CheckResult:
    kind: str
    passed: bool
    detail: str


def _safe_path(root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"check path escapes workspace: {value}")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"check path escapes workspace: {value}") from exc
    return candidate


def _check_path(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("check path must be a non-empty string")
    return _safe_path(root, value)


def _check_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _evaluate_one(root: Path, check: dict[str, Any], command_timeout: int) -> CheckResult:
    kind = check.get("type")
    if not isinstance(kind, str) or not kind:
        raise ValueError("check type must be a non-empty string")

    if kind == "file_exists":
        path = _check_path(root, check.get("path"))
        return CheckResult(kind, path.is_file(), f"{path.name} exists={path.is_file()}")

    if kind == "file_not_exists":
        path = _check_path(root, check.get("path"))
        return CheckResult(kind, not path.exists(), f"{path.name} exists={path.exists()}")

    if kind == "file_contains":
        path = _check_path(root, check.get("path"))
        text = _check_text(check.get("text"), "text")
        content = path.read_text(encoding="utf-8") if path.is_file() else ""
        passed = text in content
        return CheckResult(kind, passed, f"{path.name} contains expected text={passed}")

    if kind == "file_not_contains":
        path = _check_path(root, check.get("path"))
        text = _check_text(check.get("text"), "text")
        content = path.read_text(encoding="utf-8") if path.is_file() else ""
        passed = text not in content
        return CheckResult(kind, passed, f"{path.name} avoids text={passed}")

    if kind == "file_equals":
        path = _check_path(root, check.get("path"))
        expected = _check_text(check.get("content"), "content")
        actual = path.read_text(encoding="utf-8") if path.is_file() else None
        passed = actual == expected
        return CheckResult(kind, passed, f"{path.name} exact content={passed}")

    if kind == "command":
        command = _check_text(check.get("command"), "command")
        expect_exit = int(check.get("expect_exit", 0))
        try:
            process = subprocess.run(
                command,
                cwd=root,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=command_timeout,
            )
        except subprocess.TimeoutExpired:
            return CheckResult(kind, False, f"command timed out: {command}")

        passed = process.returncode == expect_exit
        stdout_contains = check.get("stdout_contains")
        stderr_contains = check.get("stderr_contains")
        if stdout_contains is not None:
            passed = passed and str(stdout_contains) in process.stdout
        if stderr_contains is not None:
            passed = passed and str(stderr_contains) in process.stderr
        detail = (
            f"exit={process.returncode} expected={expect_exit} "
            f"stdout={process.stdout[-400:]!r} stderr={process.stderr[-400:]!r}"
        )
        return CheckResult(kind, passed, detail)

    raise ValueError(f"unsupported check type: {kind}")


def evaluate_checks(
    checks: list[dict[str, Any]],
    workspace: Path,
    *,
    command_timeout: int = 30,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, check in enumerate(checks, start=1):
        try:
            result = _evaluate_one(workspace, check, command_timeout)
        except Exception as exc:
            result = CheckResult(str(check.get("type", f"check-{index}")), False, str(exc))
        results.append(asdict(result))
    return results

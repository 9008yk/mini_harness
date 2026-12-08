"""Run reproducible mini-harness evaluations and write reports."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from mini_harness.harness import Harness
from mini_harness.model import ChatModel, ModelReply, OpenAIChatModel, ToolCall

from .checks import evaluate_checks

# 评估用例的数据类型
@dataclass
class EvalCase:
    id: str
    description: str
    task: str
    files: dict[str, str]
    checks: list[dict[str, Any]]
    mock_steps: list[dict[str, Any]]


def _safe_relative(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} must stay inside the case workspace: {value}")
    return path.as_posix()


def _case_from_dict(raw: dict[str, Any]) -> EvalCase:
    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("case id must contain only letters, digits, '-' or '_'")

    files_raw = raw.get("files", {})
    if not isinstance(files_raw, dict):
        raise ValueError(f"{case_id}: files must be an object")
    files: dict[str, str] = {}
    for path, content in files_raw.items():
        safe_path = _safe_relative(path, f"{case_id}.files.path")
        if not isinstance(content, str):
            raise ValueError(f"{case_id}: file content must be a string: {path}")
        files[safe_path] = content

    checks = raw.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError(f"{case_id}: checks must be a non-empty list")

    mock_steps = raw.get("mock_steps", [])
    if not isinstance(mock_steps, list):
        raise ValueError(f"{case_id}: mock_steps must be a list")

    task = raw.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"{case_id}: task must be a non-empty string")
    description = raw.get("description", "")
    if not isinstance(description, str):
        description = str(description)

    return EvalCase(
        id=case_id,
        description=description,
        task=task,
        files=files,
        checks=checks,
        mock_steps=mock_steps,
    )


def load_cases(path: str | Path) -> list[EvalCase]:
    source = Path(path)
    if source.is_dir():
        files = sorted(source.glob("*.json"))
    else:
        files = [source]
    if not files:
        raise FileNotFoundError(f"no case files found under: {source}")

    cases: list[EvalCase] = []
    for file in files:
        raw = json.loads(file.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("cases")
        if not isinstance(items, list):
            raise ValueError(f"{file}: expected a list or an object with a cases list")
        cases.extend(_case_from_dict(item) for item in items)

    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"duplicate case id: {case.id}")
        seen.add(case.id)
    return cases


def _write_workspace(case: EvalCase, root: Path) -> None:
    for relative, content in case.files.items():
        destination = (root / relative).resolve()
        try:
            destination.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"case path escapes workspace: {relative}") from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")


class ScriptedModel:
    """Deterministic model used by the mock evaluation mode."""

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps = steps
        self.index = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelReply:
        del messages, tools
        if self.index >= len(self.steps):
            return ModelReply("Scripted model finished.", [])

        step_index = self.index
        step = self.steps[self.index]
        self.index += 1
        if not isinstance(step, dict):
            raise ValueError(f"mock step {step_index} must be an object")

        raw_actions = step.get("tools")
        if raw_actions is None and "tool" in step:
            raw_actions = [
                {
                    "name": step.get("tool"),
                    "arguments": step.get("arguments", {}),
                }
            ]
        if raw_actions is None:
            raw_actions = []
        if not isinstance(raw_actions, list):
            raise ValueError(f"mock step {step_index}.tools must be a list")

        calls: list[ToolCall] = []
        for action_index, action in enumerate(raw_actions):
            if not isinstance(action, dict):
                raise ValueError(f"mock action {step_index}.{action_index} must be an object")
            name = action.get("name")
            arguments = action.get("arguments", {})
            if not isinstance(name, str) or not name:
                raise ValueError(f"mock action {step_index}.{action_index} has no name")
            if not isinstance(arguments, dict):
                raise ValueError(f"mock action {step_index}.{action_index} arguments must be an object")
            calls.append(
                ToolCall(
                    id=f"scripted-{step_index}-{action_index}",
                    name=name,
                    arguments=arguments,
                )
            )

        content = step.get("content")
        if content is not None and not isinstance(content, str):
            content = str(content)
        return ModelReply(content=content, tool_calls=calls)


def _count_tool_errors(trace_path: str | None) -> int:
    if not trace_path:
        return 0
    path = Path(trace_path)
    if not path.exists():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "tool_result" and event.get("status") == "error":
            count += 1
    return count

# 运行评估用例,这个函数会在run_cases中调用
def run_case(
    case: EvalCase,
    *,
    output_dir: Path,
    run_id: str,
    model_factory: Callable[[EvalCase], ChatModel],
    max_steps: int,
    max_seconds: int,
    command_timeout: int,
    keep_workdirs: bool = False,
) -> dict[str, Any]:
    # 创建临时工作目录
    workdir = Path(tempfile.mkdtemp(prefix=f"mini-harness-eval-{case.id}-"))
    started = time.perf_counter()
    status = "error"
    steps = 0
    answer = ""
    trace_path: str | None = None
    error = ""

    try:
        # 把case.files中的文件写入工作目录
        _write_workspace(case, workdir)
        try:
            model = model_factory(case)
            harness = Harness(
                model=model,
                workspace=workdir,
                trace_dir=output_dir / "traces" / run_id,
                max_steps=max_steps,
                max_seconds=max_seconds,
            )
            result = harness.run(case.task)
            status = result.status
            steps = result.steps
            answer = result.answer
            trace_path = str(result.trace_path)
        except Exception as exc:
            error = str(exc)

        check_results = evaluate_checks(
            case.checks,
            workdir,
            command_timeout=command_timeout,
        )
        # 一个case通过的条件是harness的运行状态是completed,所有checks都通过了
        passed = status == "completed" and bool(check_results) and all(
            item["passed"] for item in check_results
        )
        # 统计工具调用中的错误次数
        tool_errors = _count_tool_errors(trace_path)
        # 计算运行时间
        duration = round(time.perf_counter() - started, 4)

        # 复制失败的case工作空间到报告目录
        artifact_path: str | None = None
        if keep_workdirs and not passed:
            artifact = output_dir / "artifacts" / f"{run_id}-{case.id}"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(workdir, artifact)
            artifact_path = str(artifact)

        return {
            "case_id": case.id,
            "description": case.description,
            "passed": passed,
            "status": status,
            "steps": steps,
            "duration_seconds": duration,
            "tool_errors": tool_errors,
            "answer": answer,
            "error": error,
            "trace_path": trace_path,
            "artifact_path": artifact_path,
            "checks": check_results,
        }
    except Exception as exc:
        return {
            "case_id": case.id,
            "description": case.description,
            "passed": False,
            "status": "error",
            "steps": steps,
            "duration_seconds": round(time.perf_counter() - started, 4),
            "tool_errors": 0,
            "answer": answer,
            "error": str(exc),
            "trace_path": trace_path,
            "artifact_path": None,
            "checks": [],
        }
    finally:
        # 删除临时工作目录
        shutil.rmtree(workdir, ignore_errors=True)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Mini Harness Evaluation",
        "",
        f"- Run: `{report['run_id']}`",
        f"- Mode: `{report['mode']}`",
        f"- Model: `{report['model']}`",
        f"- Total: {report['total']}",
        f"- Passed: {report['passed']}",
        f"- Failed: {report['failed']}",
        f"- Pass rate: {report['pass_rate']:.2%}",
        f"- Duration: {report['duration_seconds']:.2f}s",
        "",
        "| Case | Passed | Status | Steps | Tool errors | Duration |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for result in report["results"]:
        lines.append(
            f"| {result['case_id']} | {result['passed']} | {result['status']} | "
            f"{result['steps']} | {result['tool_errors']} | "
            f"{result['duration_seconds']:.2f}s |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

# 运行评估用例组
def run_cases(
    cases: list[EvalCase],
    *,
    output_dir: Path,
    model_factory: Callable[[EvalCase], ChatModel],
    mode: str,
    model_name: str,
    max_steps: int = 12,
    max_seconds: int = 180,
    command_timeout: int = 30,
    keep_workdirs: bool = False,
) -> tuple[dict[str, Any], Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    started = time.perf_counter()
    results: list[dict[str, Any]] = []

    for case in cases:
        print(f"[eval] {case.id}", flush=True)
        result = run_case(
            case,
            output_dir=output_dir,
            run_id=run_id,
            model_factory=model_factory,
            max_steps=max_steps,
            max_seconds=max_seconds,
            command_timeout=command_timeout,
            keep_workdirs=keep_workdirs,
        )
        results.append(result)
        print(
            f"[eval] {case.id}: {'PASS' if result['passed'] else 'FAIL'} "
            f"({result['status']})",
            flush=True,
        )

    passed = sum(1 for result in results if result["passed"])
    report = {
        "run_id": run_id,
        "mode": mode,
        "model": model_name,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": passed / len(results) if results else 0.0,
        "duration_seconds": round(time.perf_counter() - started, 4),
        "results": results,
    }
    report_path = output_dir / f"{run_id}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(report, output_dir / f"{run_id}.md")
    return report, report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run mini-harness evaluation cases.")
    parser.add_argument("--cases", default="evaluation/cases.json")
    parser.add_argument("--out", default="evaluation/reports")
    parser.add_argument("--mock", action="store_true", help="use scripted mock steps")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-seconds", type=int, default=180)
    parser.add_argument("--command-timeout", type=int, default=30)
    parser.add_argument(
        "--keep-workdirs",
        action="store_true",
        help="copy failed case workspaces into the report directory",
    )
    return parser

""" 入口文件 """
def main(argv: list[str] | None = None) -> int:
    # 解析命令行参数
    args = build_parser().parse_args(argv)
    # 加载评估用例
    cases = load_cases(args.cases)
    if not args.mock and not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is required unless --mock is used.")
        return 2

    if args.mock:
        model_name = "scripted"

        def model_factory(case: EvalCase) -> ChatModel:
            return ScriptedModel(case.mock_steps)

        mode = "mock"
    else:
        model_name = args.model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"

        def model_factory(case: EvalCase) -> ChatModel:
            del case
            return OpenAIChatModel(model=args.model, base_url=args.base_url)

        mode = "api"

    report, report_path = run_cases(
        cases,
        output_dir=Path(args.out),
        model_factory=model_factory,
        mode=mode,
        model_name=model_name,
        max_steps=args.max_steps,
        max_seconds=args.max_seconds,
        command_timeout=args.command_timeout,
        keep_workdirs=args.keep_workdirs,
    )
    print(f"report: {report_path}")
    print(f"pass rate: {report['pass_rate']:.2%} ({report['passed']}/{report['total']})")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

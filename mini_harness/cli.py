"""Command-line entry point for the mini harness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .harness import Harness
from .model import MockModel, ModelError, OpenAIChatModel
from .tools import build_tool_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="A small coding-agent harness with a tool loop and JSONL traces."
    )
    parser.add_argument("task", nargs="?", help="task for the agent")
    parser.add_argument(
        "--workspace",
        default=".",
        help="workspace directory the agent may touch (default: current directory)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="use the deterministic offline model instead of an API",
    )
    parser.add_argument("--model", default=None, help="model name for the API client")
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL, such as https://example.com/v1",
    )
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--trace-dir",
        default=None,
        help="trace directory; defaults to WORKSPACE/.mini_harness/traces",
    )
    parser.add_argument(
        "--allow-dangerous",
        action="store_true",
        help="allow commands blocked by the dangerous-command filter",
    )
    return parser


def _confirm_dangerous(message: str, allow_dangerous: bool) -> bool:
    if allow_dangerous:
        return True
    if not sys.stdin.isatty():
        return False
    print(message)
    answer = input("Allow this command? [y/N] ").strip().lower()
    return answer in {"y", "yes"}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = Path(args.workspace).expanduser()
    task = args.task
    if not task:
        if not sys.stdin.isatty():
            print("A task argument is required in non-interactive mode.", file=sys.stderr)
            return 2
        task = input("Task: ").strip()
    if not task:
        print("Task must not be empty.", file=sys.stderr)
        return 2

    try:
        model = (
            MockModel()
            if args.mock
            else OpenAIChatModel(
                model=args.model,
                base_url=args.base_url,
                timeout=args.timeout,
            )
        )
        harness = Harness(
            model=model,
            workspace=workspace,
            tools=build_tool_registry(),
            trace_dir=args.trace_dir,
            max_steps=args.max_steps,
            max_seconds=args.timeout,
            confirm=lambda message: _confirm_dangerous(
                message,
                args.allow_dangerous,
            ),
        )
    except (ModelError, ValueError) as exc:
        print(f"INIT ERROR: {exc}", file=sys.stderr)
        return 2

    result = harness.run(task)
    print(result.answer)
    print(f"\nstatus: {result.status}")
    print(f"steps: {result.steps}")
    print(f"trace: {result.trace_path}")
    return 0 if result.status == "completed" else 1

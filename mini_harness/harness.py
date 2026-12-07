"""The core model -> tool -> observation loop."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .model import ChatModel, ModelReply, ToolCall
from .tools import ToolContext, ToolRegistry, build_tool_registry
from .trace import TraceWriter


DEFAULT_SYSTEM_PROMPT = """You are a careful coding agent.
Work only inside the provided workspace.
Use tools to inspect files before making changes.
Never claim that an action happened unless a tool result confirms it.
Prefer small, verifiable edits and run relevant tests after changing code.
Do not access secrets. Stop when the task is complete or when you are blocked.
"""


@dataclass
class RunResult:
    run_id: str
    status: str
    answer: str
    steps: int
    trace_path: Path


class Harness:
    # 初始化方法
    def __init__(
        self,
        *,
        model: ChatModel,
        workspace: str | Path,
        tools: ToolRegistry | None = None,
        trace_dir: str | Path | None = None,
        max_steps: int = 12,
        max_seconds: int = 180,
        confirm: Callable[[str], bool] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.model = model
        self.workspace = Path(workspace).resolve()
        if not self.workspace.exists():
            raise ValueError(f"workspace does not exist: {self.workspace}")
        if not self.workspace.is_dir():
            raise ValueError(f"workspace is not a directory: {self.workspace}")

        self.tools = tools or build_tool_registry()
        self.trace_dir = Path(trace_dir) if trace_dir else self.workspace / ".mini_harness" / "traces"
        self.max_steps = max(1, max_steps)
        self.max_seconds = max(1, max_seconds)
        self.confirm = confirm
        self.system_prompt = system_prompt

    # 运行方法
    def run(self, task: str) -> RunResult:
        if not task or not task.strip():
            raise ValueError("task must be a non-empty string")

        run_id = uuid.uuid4().hex[:12]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        trace = TraceWriter(self.trace_dir / f"{stamp}-{run_id}.jsonl")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        started = time.monotonic()
        trace.write(
            "run_start",
            run_id=run_id,
            task=task,
            workspace=str(self.workspace),
            max_steps=self.max_steps,
            max_seconds=self.max_seconds,
        )

        # 运行循环
        for step in range(1, self.max_steps + 1):
            elapsed = time.monotonic() - started
            if elapsed > self.max_seconds:
                return self._finish(
                    trace,
                    run_id,
                    step - 1,
                    "timeout",
                    f"Stopped after {self.max_seconds} seconds.",
                )

            trace.write("model_request", step=step, message_count=len(messages))
            try:
                reply = self.model.chat(messages, self.tools.schemas())
            except Exception as exc:
                trace.write("model_error", step=step, error=str(exc))
                return self._finish(
                    trace,
                    run_id,
                    step,
                    "failed",
                    f"Model error: {exc}",
                )

            trace.write(
                "model_reply",
                step=step,
                content=reply.content,
                tool_calls=[
                    {"id": call.id, "name": call.name, "arguments": call.arguments}
                    for call in reply.tool_calls
                ],
            )
            messages.append(self._assistant_message(reply))

            if not reply.tool_calls:
                return self._finish(
                    trace,
                    run_id,
                    step,
                    "completed",
                    reply.content or "",
                )

            # 执行工具调用
            for call in reply.tool_calls:
                trace.write(
                    "tool_start",
                    step=step,
                    call_id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                )
                try:
                    result = self.tools.execute(
                        call.name,
                        call.arguments,
                        ToolContext(
                            workspace=self.workspace,
                            confirm=self.confirm,
                        ),
                    )
                    trace.write(
                        "tool_result",
                        step=step,
                        call_id=call.id,
                        name=call.name,
                        status="ok",
                        result=result,
                    )
                except Exception as exc:
                    result = f"ERROR: {exc}"
                    trace.write(
                        "tool_result",
                        step=step,
                        call_id=call.id,
                        name=call.name,
                        status="error",
                        result=result,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": result,
                    }
                )

        return self._finish(
            trace,
            run_id,
            self.max_steps,
            "max_steps",
            f"Stopped after reaching max_steps={self.max_steps}.",
        )











# 辅助方法一: 处理模型回复
    @staticmethod
    def _assistant_message(reply: ModelReply) -> dict[str, Any]:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": reply.content,
        }
        if reply.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            call.arguments,
                            ensure_ascii=False,
                        ),
                    },
                }
                for call in reply.tool_calls
            ]
        return message

# 辅助方法二
    @staticmethod
    def _finish(
        trace: TraceWriter,
        run_id: str,
        steps: int,
        status: str,
        answer: str,
    ) -> RunResult:
        trace.write(
            "run_end",
            run_id=run_id,
            status=status,
            steps=steps,
            answer=answer,
        )
        return RunResult(
            run_id=run_id,
            status=status,
            answer=answer,
            steps=steps,
            trace_path=trace.path,
        )

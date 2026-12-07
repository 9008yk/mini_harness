"""Model adapters for OpenAI-compatible chat completions and offline demos."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


class ModelError(RuntimeError):
    """Raised when the model API or response is invalid."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelReply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelReply:
        """Return the next model decision."""


class OpenAIChatModel:
    """Minimal OpenAI-compatible chat completions client using urllib."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ModelError(
                "OPENAI_API_KEY is required unless --mock is used. "
                "Set it in the environment or use --mock."
            )

        self.base_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelReply:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }
        data = self._post(payload)
        return self._parse_reply(data)

    def _url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self._url(),
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ModelError(
                f"model API returned HTTP {exc.code}: {detail[:1000]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ModelError(f"could not reach model API: {exc.reason}") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ModelError("model API returned invalid JSON") from exc

        if not isinstance(parsed, dict):
            raise ModelError("model API response must be a JSON object")
        return parsed

    @staticmethod
    def _parse_reply(data: dict[str, Any]) -> ModelReply:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelError("model API response has no choices")

        first = choices[0]
        if not isinstance(first, dict):
            raise ModelError("model choice is not an object")

        message = first.get("message")
        if not isinstance(message, dict):
            raise ModelError("model response has no message")

        tool_calls: list[ToolCall] = []
        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise ModelError("message.tool_calls must be a list")

        for index, raw_call in enumerate(raw_calls):
            if not isinstance(raw_call, dict):
                raise ModelError("tool call is not an object")
            function = raw_call.get("function")
            if not isinstance(function, dict):
                raise ModelError("tool call has no function")

            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise ModelError("tool call function name is missing")

            raw_arguments = function.get("arguments", "{}")
            if isinstance(raw_arguments, dict):
                arguments = raw_arguments
            elif isinstance(raw_arguments, str):
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError as exc:
                    raise ModelError(
                        f"tool call arguments for {name} are not valid JSON"
                    ) from exc
            else:
                raise ModelError(f"tool call arguments for {name} have invalid type")

            if not isinstance(arguments, dict):
                raise ModelError(f"tool call arguments for {name} must be an object")

            call_id = raw_call.get("id") or f"call_{index}"
            tool_calls.append(
                ToolCall(id=str(call_id), name=name, arguments=arguments)
            )

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            content = str(content)

        return ModelReply(content=content, tool_calls=tool_calls)


class MockModel:
    """Deterministic model used for offline smoke tests and demos."""

    def __init__(self) -> None:
        self.step = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelReply:
        del messages, tools
        self.step += 1

        if self.step == 1:
            return ModelReply(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="mock-list",
                        name="list_files",
                        arguments={"path": ".", "max_depth": 2},
                    )
                ],
            )

        if self.step == 2:
            return ModelReply(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="mock-write",
                        name="write_file",
                        arguments={
                            "path": "MOCK_OUTPUT.md",
                            "content": (
                                "# Mini Harness Mock Run\n\n"
                                "This file was created by the local tool loop.\n"
                            ),
                        },
                    )
                ],
            )

        return ModelReply(
            content="Mock run completed. Wrote MOCK_OUTPUT.md and stopped.",
            tool_calls=[],
        )

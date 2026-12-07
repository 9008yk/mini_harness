from pathlib import Path

from mini_harness.harness import Harness
from mini_harness.model import MockModel, ModelReply, ToolCall


def test_mock_model_runs_a_real_tool_loop(tmp_path: Path) -> None:
    harness = Harness(
        model=MockModel(),
        workspace=tmp_path,
        trace_dir=tmp_path / "traces",
    )

    result = harness.run("create a demo output file")

    assert result.status == "completed"
    assert result.steps == 3
    assert (tmp_path / "MOCK_OUTPUT.md").exists()
    assert result.trace_path.exists()


class EndlessToolModel:
    def __init__(self) -> None:
        self.step = 0

    def chat(self, messages, tools) -> ModelReply:
        del messages, tools
        self.step += 1
        return ModelReply(
            content=None,
            tool_calls=[
                ToolCall(
                    id=f"call-{self.step}",
                    name="list_files",
                    arguments={"path": "."},
                )
            ],
        )


def test_max_steps_stops_the_loop(tmp_path: Path) -> None:
    harness = Harness(
        model=EndlessToolModel(),
        workspace=tmp_path,
        trace_dir=tmp_path / "traces",
        max_steps=2,
    )

    result = harness.run("keep calling a tool")

    assert result.status == "max_steps"
    assert result.steps == 2
    assert result.trace_path.exists()

from pathlib import Path

from evaluation.runner import EvalCase, ScriptedModel, load_cases, run_cases


def test_starter_suite_has_twenty_cases() -> None:
    cases = load_cases(Path(__file__).parents[1] / "evaluation" / "cases.json")

    assert len(cases) == 20
    assert len({case.id for case in cases}) == 20


def test_evaluation_case_passes_with_scripted_model(tmp_path: Path) -> None:
    case = EvalCase(
        id="unit_pass",
        description="replace a value",
        task="Change value.txt to hello",
        files={"value.txt": "old"},
        mock_steps=[
            {
                "tools": [
                    {
                        "name": "replace_text",
                        "arguments": {
                            "path": "value.txt",
                            "old": "old",
                            "new": "hello",
                        },
                    }
                ]
            },
            {"content": "done"},
        ],
        checks=[
            {"type": "file_contains", "path": "value.txt", "text": "hello"}
        ],
    )

    report, report_path = run_cases(
        [case],
        output_dir=tmp_path / "reports",
        model_factory=lambda item: ScriptedModel(item.mock_steps),
        mode="mock",
        model_name="scripted",
        max_steps=4,
        max_seconds=10,
        command_timeout=10,
    )

    assert report["passed"] == 1
    assert report["failed"] == 0
    assert report_path.exists()
    assert (tmp_path / "reports" / "traces").exists()


def test_evaluation_case_reports_failed_check(tmp_path: Path) -> None:
    case = EvalCase(
        id="unit_fail",
        description="do nothing",
        task="This case should fail",
        files={"value.txt": "old"},
        mock_steps=[{"content": "I did nothing."}],
        checks=[
            {"type": "file_contains", "path": "value.txt", "text": "expected"}
        ],
    )

    report, _ = run_cases(
        [case],
        output_dir=tmp_path / "reports",
        model_factory=lambda item: ScriptedModel(item.mock_steps),
        mode="mock",
        model_name="scripted",
        max_steps=4,
        max_seconds=10,
        command_timeout=10,
    )

    assert report["passed"] == 0
    assert report["failed"] == 1
    assert report["results"][0]["checks"][0]["passed"] is False

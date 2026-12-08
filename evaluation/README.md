# Mini Harness Evaluation

This directory contains a small, deterministic evaluation harness.

## Run the offline evaluation

```powershell
cd C:\Users\Yang\Desktop\mini-harness
python -m evaluation.runner --mock
```

The runner:

1. Copies each case into a temporary workspace.
2. Runs the existing `Harness` against the scripted model.
3. Executes the case checks in the workspace.
4. Writes a JSON report and a Markdown summary.

Reports are written under `evaluation/reports/`.

Run the unit tests:

```powershell
python -m pytest -q
```

## Run against a real model

```powershell
$env:OPENAI_API_KEY="your-key"
$env:OPENAI_MODEL="gpt-4o-mini"
python -m evaluation.runner
```

Use `--base-url` for an OpenAI-compatible gateway:

```powershell
python -m evaluation.runner --base-url "https://your-gateway.example/v1"
```

## Case format

Cases live in `evaluation/cases.json`. Each case defines:

- `task`: instruction given to the harness.
- `files`: initial workspace files.
- `checks`: deterministic success conditions.
- `mock_steps`: scripted model decisions for offline evaluation.

Supported checks:

- `file_exists`
- `file_not_exists`
- `file_contains`
- `file_not_contains`
- `file_equals`
- `command`

The initial suite has 20 cases covering multi-file bugs, recovery scenarios,
validation, package imports, documentation, and realistic test failures.

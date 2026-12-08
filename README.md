# mini-harness

A small, readable coding-agent harness. It demonstrates the core agent loop
without LangChain, CrewAI, or another orchestration framework.

## What it does

- Accepts a task in a workspace.
- Sends tools and context to an OpenAI-compatible chat model.
- Executes tool calls through a controlled tool registry.
- Returns tool observations to the model and repeats.
- Stops on a final answer, max steps, timeout, or model error.
- Writes a JSONL trace for debugging.

## Quick start

Run the deterministic offline demo:

```powershell
cd C:\Users\Yang\Desktop\mini-harness
python -m mini_harness --mock --workspace . "create a demo output"
```

Run the tests:

```powershell
python -m pytest -q
```

## Real model

The client uses the Chat Completions tool-calling format. It works with an
OpenAI-compatible endpoint.

```powershell
$env:OPENAI_API_KEY="your-key"
$env:OPENAI_MODEL="gpt-4o-mini"
python -m mini_harness --workspace . "inspect the project and summarize it"
```

For a compatible gateway:

```powershell
$env:OPENAI_BASE_URL="https://your-gateway.example/v1"
python -m mini_harness --workspace . "run the tests and fix failures"
```

## Tools

| Tool | Purpose |
|---|---|
| `list_files` | List workspace files |
| `read_file` | Read a UTF-8 file |
| `search_text` | Search files with a regex |
| `write_file` | Create or overwrite a file |
| `replace_text` | Replace exact text in a file |
| `run_command` | Run a shell command in the workspace |

All paths are resolved inside the workspace. Path traversal is rejected.

Commands matching a conservative dangerous-command filter require explicit
confirmation. The filter is a guardrail, not a sandbox. Do not run this tool
against an untrusted repository or with untrusted credentials.

## Architecture

```text
CLI
  -> Harness.run(task)
       -> model.chat(messages, tool_schemas)
       -> ToolRegistry.execute(name, arguments)
       -> append tool observation to messages
       -> repeat
  -> JSONL trace
```

The model decides what to do. The harness owns execution, path boundaries,
permissions, state, and tracing.

## Evaluation

Run the deterministic evaluation suite:

```powershell
python -m evaluation.runner --mock
```

The runner creates isolated temporary workspaces, executes each task, checks
the resulting files and commands, and writes JSON and Markdown reports under
`evaluation/reports/`.

Run the same cases against a real OpenAI-compatible model:

```powershell
$env:OPENAI_API_KEY="your-key"
python -m evaluation.runner
```

"""A stand-in for ``claude -p --output-format stream-json --verbose``, with events shaped like
agent-ab's recorded fixture (tests/fixtures/adapters/claude_real_stream.jsonl there). It runs
the ``python`` it finds on PATH, as Claude Code's Bash tool would, and reports its output."""

import json
import os
import shutil
import subprocess
import sys

if "--version" in sys.argv:
    print("2.1.999 (Claude Code)")
    sys.exit(0)

prompt = sys.stdin.read()
config = os.environ.get("CLAUDE_CONFIG_DIR", "")
path = os.environ.get("PATH")
python = shutil.which("python", path=path)
code = "import sys, numpy; print(sys.executable); print(numpy.__version__)"
run = subprocess.run([python, "-c", code], capture_output=True, text=True)
model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "default"
python3 = shutil.which("python3", path=path)
run3 = (
    subprocess.run(
        [python3, "-c", "import sys; print(sys.executable)"], capture_output=True, text=True
    )
    if python3
    else None
)


def emit(obj):
    print(json.dumps(obj), flush=True)


emit(
    {
        "type": "fake_argv",
        "argv": sys.argv[1:],
        "prompt_head": prompt[:200],
        "prompt_has_certified": "certified_check" in prompt,
        "config_dir_exists": os.path.isdir(config),
        "certified_on_path": shutil.which("certified_check", path=path),
        "python3_executable": run3.stdout.strip() if run3 else None,
    }
)
emit(
    {
        "type": "system",
        "subtype": "init",
        "cwd": os.getcwd(),
        "model": model,
        "tools": ["Bash", "Read", "Write"],
        "mcp_servers": [],
        "claude_code_version": "2.1.999",
        "memory_paths": {"auto": os.path.join(config, "projects", "p", "memory")},
    }
)
emit(
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Bash",
                    "input": {"command": f'python -c "{code}"'},
                }
            ],
        },
    }
)
emit(
    {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": run.stdout + run.stderr,
                }
            ],
        },
    }
)
first = run.stdout.splitlines()[0] if run.stdout else "?"
emit(
    {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "num_turns": 2,
        "result": f"python was {first}\nANSWER: 0.5\nCONFIDENCE: 60",
        "total_cost_usd": 0.0123,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        "modelUsage": {model: {"inputTokens": 10}},
    }
)

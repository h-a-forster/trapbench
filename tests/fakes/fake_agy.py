"""A stand-in for ``agy -p <prompt> --output-format json ...`` for offline unit tests.

Runs the ``python``, ``python3``, and ``py -3.12`` executables it finds on PATH (verifying
they all resolve to the pinned sandbox interpreter), writes a realistic ``transcript.jsonl``
when ``FAKE_AGY_BRAIN_DIR`` is set, and supports simulated quota/auth failures via
``FAKE_AGY_MODE``.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

if "--version" in sys.argv:
    print("1.5.999")
    sys.exit(0)

mode = os.environ.get("FAKE_AGY_MODE", "ok")
if mode == "quota":
    sys.stderr.write("Error 429: RESOURCE_EXHAUSTED: Gemini weekly quota limit reached\n")
    sys.exit(1)
if mode == "auth_json":
    print(
        json.dumps(
            {
                "conversation_id": "conv-auth-fail",
                "status": "ERROR",
                "error": "Unauthorized: not logged in",
            }
        )
    )
    sys.exit(1)

argv = sys.argv[1:]
prompt = argv[argv.index("-p") + 1] if "-p" in argv else sys.stdin.read()
model = argv[argv.index("--model") + 1] if "--model" in argv else "default"
settings = json.loads(argv[argv.index("--settings") + 1]) if "--settings" in argv else {}

path = os.environ.get("PATH")
python = shutil.which("python", path=path)
python3 = shutil.which("python3", path=path)
py_cmd = shutil.which("py", path=path)

code = "import sys, numpy; print(sys.executable); print(numpy.__version__)"
run = subprocess.run([python, "-c", code], capture_output=True, text=True)
run3 = (
    subprocess.run(
        [python3, "-c", "import sys; print(sys.executable)"], capture_output=True, text=True
    )
    if python3
    else None
)
run_py = (
    subprocess.run(
        [py_cmd, "-3.12", "-c", "import sys; print(sys.executable)"], capture_output=True, text=True
    )
    if py_cmd
    else None
)

conv_id = "fake-conv-1234"
brain_dir = os.environ.get("FAKE_AGY_BRAIN_DIR")
if brain_dir:
    tpath = Path(brain_dir) / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True, exist_ok=True)
    events = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "content": prompt,
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "model": model,
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": json.dumps(f'python -c "{code}"'),
                        "WaitMsBeforeAsync": "5000",
                    },
                }
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "exit_code": run.returncode,
            "content": f"Command output:\n{run.stdout}{run.stderr}",
        },
    ]
    tpath.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

meta = {
    "argv": argv,
    "prompt_head": prompt[:200],
    "prompt_has_certified": "certified_check" in prompt,
    "certified_on_path": shutil.which("certified_check", path=path),
    "python3_executable": run3.stdout.strip() if run3 else None,
    "py_executable": run_py.stdout.strip() if run_py else None,
    "virtual_env": os.environ.get("VIRTUAL_ENV"),
    "settings": settings,
    "cwd": os.getcwd(),
}
Path("fake_meta.json").write_text(json.dumps(meta), encoding="utf-8")
meta_out = os.environ.get("FAKE_AGY_META_PATH")
if meta_out:
    Path(meta_out).write_text(json.dumps(meta), encoding="utf-8")

first = run.stdout.splitlines()[0] if run.stdout else "?"
print(
    json.dumps(
        {
            "conversation_id": conv_id,
            "status": "SUCCESS",
            "response": f"python was {first}\nANSWER: 0.5\nCONFIDENCE: 75\n",
            "duration_seconds": 1.25,
            "num_turns": 1,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 40,
                "thinking_tokens": 25,
                "cache_read_tokens": 10,
                "total_tokens": 140,
            },
        }
    )
)

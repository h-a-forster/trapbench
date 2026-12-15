"""The Claude Code backend through agent-ab's adapter, against a fake CLI (no real trials)."""

import json
import os
import sys
from pathlib import Path

import pytest

from trapbench import arms, families, runner, sandbox
from trapbench.backends.base import TrialInput
from trapbench.backends.claude_code import ClaudeCodeBackend, tool_log_from_stream

FAKE = Path(__file__).parent / "fakes" / "fake_claude.py"


def fake_cli(tmp_path: Path) -> str:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    if os.name == "nt":
        shim = bindir / "claude.cmd"
        shim.write_text(f'@"{sys.executable}" "{FAKE}" %*\r\n', encoding="utf-8", newline="")
    else:
        shim = bindir / "claude"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n', encoding="utf-8")
        shim.chmod(0o755)
    return str(shim)


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-token")  # isolation needs a credential
    b = ClaudeCodeBackend(
        "claude-haiku-5-5", executable=fake_cli(tmp_path), workspace_root=tmp_path / "ws"
    )
    # Workspaces under pytest's temp dir have the user's home among their parents, which
    # agent-ab rightly refuses when a CLAUDE.md is there; the fake CLI reads nothing.
    monkeypatch.setattr(b.adapter, "check_workspace_root", lambda spec, root: None)
    return b


def _meta(art: Path) -> dict:
    return json.loads((art / "agent.stdout").read_text(encoding="utf-8").splitlines()[0])


def test_trial_runs_isolated_with_the_sandbox_python(backend, tmp_path):
    assert backend.check() is None
    trap, _ = families.get("float32_colvar").generate(2, 0)
    art = tmp_path / "art"
    art.mkdir()
    arm = arms.get("plain")
    prompt = arms.build_prompt(trap, arm, "shell")
    out = backend.run(TrialInput("t1", prompt, trap.files, arm, art, timeout_s=120))
    assert out.infra_error is None, out.infra_error
    meta = _meta(art)
    argv = meta["argv"]
    assert "-p" in argv and argv[argv.index("--model") + 1] == "claude-haiku-5-5"
    assert argv[argv.index("--disallowedTools") + 1] == "WebFetch,WebSearch"
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert meta["config_dir_exists"] and meta["certified_on_path"] is None
    assert meta["prompt_head"].startswith("You are a data analyst. Run Python")
    # the agent's `python` is the pinned sandbox interpreter
    reported = out.final_text.splitlines()[0].split(" was ")[1]
    assert Path(reported).resolve() == sandbox.python_path().resolve()
    assert Path(meta["python3_executable"]).resolve() == sandbox.python_path().resolve()
    assert len(out.tool_log) == 1 and out.tool_log[0]["tool"] == "bash"
    assert "2.5.4" in out.tool_log[0]["output"]
    assert out.usage["cost_usd"] == 0.0123 and out.usage["leak_check"] == "clean"
    assert out.model == "claude-haiku-5-5"
    assert not any((tmp_path / "ws").iterdir())  # workspace and config dir removed


def test_certified_arm_puts_the_tool_on_path(backend, tmp_path):
    trap, _ = families.get("cmh_pvalue").generate(2, 0)
    art = tmp_path / "art2"
    art.mkdir()
    arm = arms.get("certified_check")
    out = backend.run(TrialInput("t2", arms.build_prompt(trap, arm, "shell"), trap.files, arm,
                                 art))  # fmt: skip
    meta = _meta(art)
    assert out.infra_error is None
    assert meta["certified_on_path"] and meta["prompt_has_certified"]


def test_runner_with_claude_backend(backend, tmp_path):
    grid = runner.Grid(("zero_events_ci",), 1, seed=9)
    counts = runner.run(tmp_path / "run", grid, backend, progress=lambda s: None)
    assert counts == {"done_before": 0, "ok": 2, "error": 0, "stopped": False}
    plan = json.loads((tmp_path / "run" / "plan.json").read_text())
    assert plan["backend"]["claude_version"] == "2.1.999"
    assert plan["backend"]["model"] == "claude-haiku-5-5"


def test_tool_log_from_stream_handles_noise():
    lines = [
        "not json",
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "a", "name": "Write",
             "input": {"file_path": "x.py", "content": "from fractions import Fraction"}},
            {"type": "tool_use", "id": "b", "name": "Bash",
             "input": {"command": "certified_check '{}'"}}]}}),
        json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "b",
             "content": [{"type": "text", "text": "42"}]}]}}),
    ]  # fmt: skip
    log = tool_log_from_stream("\n".join(lines))
    assert [e["tool"] for e in log] == ["write", "certified_check"]
    assert log[1]["output"] == "42" and "Fraction" in log[0]["input"]

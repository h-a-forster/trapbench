"""The agy-cli backend against a fake agy CLI (no real model calls)."""

import json
import os
import sys
from pathlib import Path

import pytest

from trapbench import arms, families, runner, sandbox
from trapbench.backends.agy_cli import AgyCliBackend, tool_log_from_transcript
from trapbench.backends.base import TrialInput

FAKE = Path(__file__).parent / "fakes" / "fake_agy.py"


def fake_cli(tmp_path: Path) -> str:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    if os.name == "nt":
        shim = bindir / "agy.cmd"
        shim.write_text(f'@"{sys.executable}" "{FAKE}" %*\r\n', encoding="utf-8", newline="")
    else:
        shim = bindir / "agy"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n', encoding="utf-8")
        shim.chmod(0o755)
    return str(shim)


@pytest.fixture
def backend(tmp_path, monkeypatch):
    brain = tmp_path / "brain"
    meta = tmp_path / "meta.json"
    monkeypatch.setenv("FAKE_AGY_BRAIN_DIR", str(brain))
    monkeypatch.setenv("FAKE_AGY_META_PATH", str(meta))
    monkeypatch.setenv("VIRTUAL_ENV", "/should/be/stripped")
    b = AgyCliBackend(
        "gemini-4-neon-high",
        executable=fake_cli(tmp_path),
        workspace_root=tmp_path / "ws",
        brain_dir=brain,
    )
    return b, meta


def test_trial_runs_isolated_with_sandbox_python_and_transcript(backend, tmp_path):
    b, meta_path = backend
    assert b.check() is None
    trap, _ = families.get("float32_colvar").generate(2, 0)
    art = tmp_path / "art"
    art.mkdir()
    arm = arms.get("plain")
    prompt = arms.build_prompt(trap, arm, "shell")
    out = b.run(TrialInput("t1", prompt, trap.files, arm, art, timeout_s=120))
    assert out.infra_error is None, out.infra_error

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    argv = meta["argv"]
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--model") + 1] == "gemini-4-neon-high"
    assert "--disable-slash-commands" in argv
    assert "--dangerously-skip-permissions" in argv
    assert meta["settings"]["allowNonWorkspaceAccess"] is False
    assert "search_web" in meta["settings"]["permissions"]["deny"]
    assert meta["virtual_env"] is None
    assert meta["certified_on_path"] is None
    assert meta["prompt_head"].startswith("You are a data analyst. Run Python")

    # python, python3, and py -3.12 all resolve to the pinned sandbox interpreter
    expected_py = sandbox.python_path().resolve()
    reported = out.final_text.splitlines()[0].split(" was ")[1]
    assert Path(reported).resolve() == expected_py
    assert Path(meta["python3_executable"]).resolve() == expected_py
    assert Path(meta["py_executable"]).resolve() == expected_py

    # Tool log extracted from transcript.jsonl
    assert len(out.tool_log) == 1
    assert out.tool_log[0]["tool"] == "bash"
    assert "2.5.4" in out.tool_log[0]["output"]
    assert out.usage["input_tokens"] == 100
    assert out.usage["thinking_tokens"] == 25
    assert out.usage["agy_version"] == "1.5.999"
    assert out.model == "gemini-4-neon-high"
    assert not any((tmp_path / "ws").iterdir())  # workspace and tools dir removed


def test_certified_arm_puts_tool_on_path(backend, tmp_path):
    b, meta_path = backend
    trap, _ = families.get("cmh_pvalue").generate(2, 0)
    art = tmp_path / "art2"
    art.mkdir()
    arm = arms.get("certified_check")
    out = b.run(TrialInput("t2", arms.build_prompt(trap, arm, "shell"), trap.files, arm, art))
    assert out.infra_error is None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["certified_on_path"] and meta["prompt_has_certified"]


def test_runner_with_agy_backend_records_provenance(backend, tmp_path):
    b, _ = backend
    grid = runner.Grid(("zero_events_ci",), 1, seed=9)
    counts = runner.run(tmp_path / "run", grid, b, progress=lambda s: None)
    assert counts == {"done_before": 0, "ok": 2, "error": 0, "stopped": False}
    plan = json.loads((tmp_path / "run" / "plan.json").read_text(encoding="utf-8"))
    assert plan["backend"]["backend"] == "agy-cli"
    assert plan["backend"]["model"] == "gemini-4-neon-high"
    assert plan["backend"]["agy_version"] == "1.5.999"
    assert plan["backend"]["disable_slash_commands"] is True


@pytest.mark.parametrize("mode", ["quota", "auth_json"])
def test_auth_or_quota_error_stops_runner_immediately(backend, tmp_path, monkeypatch, mode):
    b, _ = backend
    monkeypatch.setenv("FAKE_AGY_MODE", mode)
    grid = runner.Grid(("zero_events_ci",), 2, seed=11)  # 4 trials total
    counts = runner.run(tmp_path / "run", grid, b, progress=lambda s: None)
    # Stopped after the very first error: no retry-hammering on remaining 3 trials
    assert counts == {"done_before": 0, "ok": 0, "error": 1, "stopped": True}
    assert b.check() is not None and "auth/quota/rate-limit" in b.check()


def test_missing_executable_fails_check():
    b = AgyCliBackend("gemini-4-neon-high", executable="definitely-not-a-real-agy-binary-xyz")
    assert b.check() is not None


def test_cli_constructs_agy_backend(tmp_path):
    import argparse

    from trapbench import cli

    args = argparse.Namespace(
        backend="agy-cli",
        model="gemini-4-neon-high",
        agy_executable=fake_cli(tmp_path),
        effort="high",
    )
    b = cli._backend(args)
    assert isinstance(b, AgyCliBackend)
    assert b.model == "gemini-4-neon-high"
    assert b.effort == "high"
    assert b.check() is None


def test_tool_log_from_transcript_parses_commands_writes_and_noise():
    lines = [
        "not json",
        json.dumps(
            {
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "write_file",
                        "args": {
                            "Path": '"solve.py"',
                            "Content": '"from fractions import Fraction\\nprint(Fraction(1, 3))"',
                        },
                    },
                    {
                        "name": "run_command",
                        "args": {"CommandLine": "\"certified_check '{}'\""},
                    },
                ],
            }
        ),
        json.dumps({"type": "GENERIC", "content": "wrote file"}),
        json.dumps({"type": "GENERIC", "content": "42"}),
    ]
    log = tool_log_from_transcript("\n".join(lines))
    assert [e["tool"] for e in log] == ["write", "certified_check"]
    assert "Fraction" in log[0]["input"]
    assert log[1]["output"] == "42"

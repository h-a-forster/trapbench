"""Claude Code (``claude -p``) through agent-ab's isolated trial runner.

agent-ab's ``claude-code`` adapter builds the invocation (stream-json output, an empty
per-trial config directory, an allow-listed environment, no MCP servers) and parses the
result and the init event, including its leak check; ``agent_ab.proc.run_process`` runs it
with a timeout that kills the whole process tree. trapbench adds the task files, puts the
pinned sandbox interpreter first on the agent's PATH as ``python`` and ``python3``, disables
web tools, and
reads the tool log from the stream.

Claude Code runs Python through its own Bash tool, so the sandbox's guard (no sockets, no
child processes) applies to the Python it runs, but not to other shell commands.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from agent_ab.adapters.claude_code import ClaudeCodeAdapter, isolated_env
from agent_ab.model import AgentSpec, TrialContext
from agent_ab.model import Arm as AbArm
from agent_ab.model import Task as AbTask
from agent_ab.proc import build_env, run_process
from agent_ab.workspace import default_workspace_root

from trapbench import sandbox
from trapbench.backends.base import TrialInput, TrialOutput

DISALLOWED = "WebFetch,WebSearch"


class ClaudeCodeBackend:
    name = "claude-code"
    interface = "shell"

    def __init__(
        self,
        model: str,
        *,
        executable: str = "claude",
        effort: str | None = None,
        max_turns: int = 30,
        max_budget_usd: float = 1.0,
        workspace_root: Path | None = None,
        isolation: bool = True,
        pass_env: tuple[str, ...] = (),
    ):
        self.model = model
        self.workspace_root = Path(workspace_root) if workspace_root else None
        self.adapter = ClaudeCodeAdapter()
        options: dict = {
            "executable": executable,
            "max_turns": max_turns,
            "max_budget_usd": max_budget_usd,
            "isolation": isolation,
        }
        if pass_env:
            options["pass_env"] = list(pass_env)
        self.spec = AgentSpec(
            adapter="claude-code", model=model, effort=effort,
            args=("--disallowedTools", DISALLOWED), options=options,
        )  # fmt: skip

    # ------------------------------------------------------------------ contract

    def describe(self) -> dict:
        return {
            "backend": self.name, "model": self.model, "effort": self.spec.effort,
            "options": {k: v for k, v in self.spec.options.items() if k != "pass_env"},
            "disallowed_tools": DISALLOWED, "claude_version": self.adapter.version(self.spec),
        }  # fmt: skip

    def check(self) -> str | None:
        problems = self.adapter.validate(self.spec)
        if problems:
            return "; ".join(problems)
        problem = self.adapter.check_available(self.spec)
        if problem:
            return problem
        root = self._root()
        return self.adapter.check_workspace_root(self.spec, root)

    def _root(self) -> Path:
        return self.workspace_root or default_workspace_root()

    def run(self, trial: TrialInput) -> TrialOutput:
        start = time.monotonic()
        root = self._root()
        root.mkdir(parents=True, exist_ok=True)
        problem = self.adapter.check_workspace_root(self.spec, root)
        if problem:
            return TrialOutput(model=self.model, infra_error=problem)
        ws = Path(tempfile.mkdtemp(prefix="trapbench-", dir=root))
        tools = Path(str(ws) + ".tools")
        try:
            sandbox.write_files(trial.files, ws)
            _write_shims(tools, certified="certified_check" in trial.arm.tools)
            out = self._run(trial, ws, [str(sandbox.bin_dir()), str(tools)])
        finally:
            shutil.rmtree(ws, ignore_errors=True)
            shutil.rmtree(tools, ignore_errors=True)
        out.duration_s = time.monotonic() - start
        return out

    def _run(self, trial: TrialInput, ws: Path, path_dirs: list[str]) -> TrialOutput:
        base_path = isolated_env(os.environ, self.spec.options.get("pass_env", ())).get("PATH", "")
        spec = AgentSpec(
            adapter=self.spec.adapter, model=self.spec.model, effort=self.spec.effort,
            args=self.spec.args, options=self.spec.options,
            env={"PATH": os.pathsep.join(path_dirs + [base_path])},
        )  # fmt: skip
        task = AbTask(id=trial.trial_id, path=ws, prompt=trial.prompt, check="true")
        ctx = TrialContext(
            spec=spec, task=task, arm=AbArm(name=trial.arm.name, agent=spec), repeat=0,
            attempt=0, prompt=trial.prompt, workspace=ws, artifacts=trial.artifacts, seed=0,
        )  # fmt: skip
        inv = self.adapter.build(ctx)
        stdout, stderr = trial.artifacts / "agent.stdout", trial.artifacts / "agent.stderr"
        try:
            result = run_process(
                inv.argv, cwd=inv.cwd or ws, env=build_env(inv.env, inv.base_env),
                timeout_s=trial.timeout_s, stdout_path=stdout, stderr_path=stderr,
                stdin_text=inv.stdin,
            )  # fmt: skip
        finally:
            for d in inv.temp_dirs:
                shutil.rmtree(d, ignore_errors=True)
        usage = self.adapter.parse(ctx, result)
        text = stdout.read_text(encoding="utf-8", errors="replace") if stdout.exists() else ""
        out = TrialOutput(
            final_text=usage.final_message or "",
            tool_log=tool_log_from_stream(text),
            usage={
                "cost_usd": usage.cost_usd, "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens, "turns": usage.turns,
                "cache_read_tokens": usage.cache_read_tokens,
                "cache_write_tokens": usage.cache_write_tokens, "models": usage.models,
                "agent_version": usage.agent_version, "leak_check": usage.leak_check,
                "timed_out": result.timed_out, "exit_code": result.exit_code,
            },
            model=(usage.models or [self.model])[0],
            infra_error=usage.infra_error,
        )  # fmt: skip
        if result.timed_out and not out.final_text:
            out.final_text = ""  # a timeout is the agent's outcome: scored as no answer
        return out


def tool_log_from_stream(text: str) -> list[dict]:
    """Tool calls and their results from a ``stream-json`` transcript."""
    calls: dict[str, dict] = {}
    order: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []
        for block in content:
            if not isinstance(block, dict):
                continue
            if ev.get("type") == "assistant" and block.get("type") == "tool_use":
                name = str(block.get("name", ""))
                inp = block.get("input") or {}
                if name == "Bash":
                    shown = str(inp.get("command", ""))
                    tool = "certified_check" if "certified_check" in shown else "bash"
                else:
                    shown = json.dumps(inp, ensure_ascii=False)
                    tool = name.lower()
                tid = str(block.get("id", len(order)))
                calls[tid] = {"tool": tool, "input": shown, "output": ""}
                order.append(tid)
            elif ev.get("type") == "user" and block.get("type") == "tool_result":
                tid = str(block.get("tool_use_id", ""))
                if tid in calls:
                    res = block.get("content")
                    if isinstance(res, list):
                        res = "\n".join(str(c.get("text", "")) for c in res if isinstance(c, dict))
                    calls[tid]["output"] = str(res)[:20_000]
    return [calls[t] for t in order]


def _write_shim(folder: Path, name: str, exe: Path, args: str = "") -> None:
    """A command ``name`` on the agent's PATH that runs ``exe args ...``, for Git Bash or
    POSIX shells (no extension) and for cmd.exe (``.cmd``)."""
    folder.mkdir(parents=True, exist_ok=True)
    pre = f" {args}" if args else ""
    sh = folder / name
    script = f'#!/bin/sh\nexec "{exe.as_posix()}"{pre} "$@"\n'
    sh.write_text(script, encoding="utf-8", newline="\n")
    sh.chmod(0o755)
    (folder / f"{name}.cmd").write_text(f'@"{exe}"{pre} %*\r\n', encoding="utf-8", newline="")


def _write_shims(folder: Path, certified: bool) -> None:
    """``python3`` (the sandbox venv has only ``python`` on Windows, and agents often type
    ``python3``) and, for the certified arm, ``certified_check`` run by trapbench's own
    interpreter."""
    _write_shim(folder, "python3", sandbox.python_path())
    if certified:
        _write_shim(folder, "certified_check", Path(sys.executable), "-m trapbench.certified")

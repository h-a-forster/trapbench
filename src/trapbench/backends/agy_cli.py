"""Antigravity CLI (``agy -p --output-format json``) backend.

Runs the official ``agy`` binary in an isolated temporary workspace outside the repository
and user home, with the pinned sandbox Python first on ``PATH`` (plus ``python3``, ``py``,
and optional ``certified_check`` shims), slash commands disabled, non-workspace access
disabled, and web search denied.

``agy`` handles its own authentication; this backend never reads, copies, or touches any
login cache or OAuth token. Any authentication, quota, or rate-limit error latches a fatal
state on the backend so ``runner.py`` stops immediately without retry-hammering.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agent_ab.proc import run_process
from agent_ab.workspace import default_workspace_root

from trapbench import sandbox
from trapbench.backends.base import TrialInput, TrialOutput
from trapbench.backends.claude_code import _write_shim

DEFAULT_DENIED_TOOLS: tuple[str, ...] = ("search_web",)
OUTPUT_LIMIT = 20_000

_AUTH_QUOTA_RE = re.compile(
    r"quota|rate[ _-]?limit|too many requests|\b429\b|resource[_ ]?exhausted"
    r"|unauthori[sz]ed|unauthenticated|not logged in|login required"
    r"|invalid.*(?:token|credential|auth)|oauth|forbidden|\b401\b|\b403\b"
    r"|usage limit|limit reached|capacity exhausted|overloaded|\b529\b",
    re.IGNORECASE,
)


def _default_brain_dir() -> Path:
    return Path.home() / ".gemini" / "antigravity-cli" / "brain"


def _unwrap_arg(val) -> str:
    """``agy`` transcript tool args are often JSON-encoded strings; unwrap once when so."""
    if isinstance(val, str):
        s = val.strip()
        if len(s) >= 2 and s[0] in ('"', "[", "{"):
            try:
                decoded = json.loads(s)
            except json.JSONDecodeError:
                return val
            return decoded if isinstance(decoded, str) else json.dumps(decoded, ensure_ascii=False)
        return val
    return json.dumps(val, ensure_ascii=False)


def tool_log_from_transcript(text: str) -> list[dict]:
    """Extract tool calls and their outputs from an ``agy`` ``transcript.jsonl`` file."""
    entries: list[dict] = []
    pending: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev_type = ev.get("type")
        if ev_type == "PLANNER_RESPONSE" and isinstance(ev.get("tool_calls"), list):
            for call in ev["tool_calls"]:
                if not isinstance(call, dict):
                    continue
                name = str(call.get("name", ""))
                args = call.get("args") if isinstance(call.get("args"), dict) else {}
                if name == "run_command":
                    shown = _unwrap_arg(args.get("CommandLine", ""))
                    tool = "certified_check" if "certified_check" in shown else "bash"
                elif name == "write_file":
                    path = _unwrap_arg(args.get("Path", ""))
                    content = _unwrap_arg(args.get("Content", ""))
                    shown = f"# {path}\n{content}" if path else content
                    tool = "write"
                elif name == "edit_file":
                    parts = []
                    if "Replacement" in args:
                        parts.append(_unwrap_arg(args["Replacement"]))
                    if "Edits" in args:
                        parts.append(_unwrap_arg(args["Edits"]))
                    shown = "\n".join(parts) if parts else _unwrap_arg(args)
                    tool = "edit"
                else:
                    unwrapped = {k: _unwrap_arg(v) for k, v in args.items()}
                    shown = json.dumps(unwrapped, ensure_ascii=False)
                    tool = name.lower()
                rec = {"tool": tool, "input": shown, "output": ""}
                entries.append(rec)
                pending.append(rec)
        elif ev_type == "GENERIC" and pending:
            target = pending.pop(0)
            target["output"] = str(ev.get("content", ""))[:OUTPUT_LIMIT]
    return entries


def _parse_json_output(text: str) -> dict | None:
    """Parse ``agy --output-format json`` stdout, tolerating leading non-JSON lines."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def _write_py_shim(folder: Path, sandbox_py: Path) -> None:
    """A ``py`` shim that maps ``py -3.12 ...`` and ``py ...`` onto the pinned sandbox Python."""
    folder.mkdir(parents=True, exist_ok=True)
    helper = folder / "_py_shim.py"
    helper.write_text(
        "import subprocess, sys\n"
        f"TARGET = {str(sandbox_py)!r}\n"
        "args = sys.argv[1:]\n"
        "if args and args[0].startswith('-3'):\n"
        "    args = args[1:]\n"
        "raise SystemExit(subprocess.run([TARGET, *args]).returncode)\n",
        encoding="utf-8",
        newline="\n",
    )
    _write_shim(folder, "py", Path(sys.executable), f'"{helper.as_posix()}"')


def _write_shims(folder: Path, certified: bool) -> None:
    sandbox_py = sandbox.python_path()
    _write_shim(folder, "python3", sandbox_py)
    _write_py_shim(folder, sandbox_py)
    if certified:
        _write_shim(folder, "certified_check", Path(sys.executable), "-m trapbench.certified")


def _child_env(path_dirs: list[str]) -> dict[str, str]:
    """Keep the host environment needed by ``agy``, prepend sandbox dirs, strip outer Python."""
    drop = {"VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"}
    env = {k: v for k, v in os.environ.items() if k.upper() not in drop}
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    existing = env.get(path_key, "")
    env[path_key] = os.pathsep.join(path_dirs + ([existing] if existing else []))
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class AgyCliBackend:
    name = "agy-cli"
    interface = "shell"

    def __init__(
        self,
        model: str,
        *,
        executable: str = "agy",
        effort: str | None = None,
        workspace_root: Path | None = None,
        brain_dir: Path | None = None,
        denied_tools: tuple[str, ...] = DEFAULT_DENIED_TOOLS,
    ):
        self.model = model
        self.executable = executable
        self.effort = effort
        self.workspace_root = Path(workspace_root) if workspace_root else None
        self.brain_dir = Path(brain_dir) if brain_dir else None
        self.denied_tools = tuple(denied_tools)
        self._cached_version: str | None = None
        self._version_probed = False
        self._fatal_error: str | None = None

    # ------------------------------------------------------------------ contract

    def _resolve_exe(self) -> str | None:
        if os.sep in self.executable or (os.altsep and os.altsep in self.executable):
            p = Path(self.executable)
            return str(p) if p.is_file() else None
        return shutil.which(self.executable)

    def _version(self) -> str | None:
        if self._version_probed:
            return self._cached_version
        self._version_probed = True
        exe = self._resolve_exe()
        if not exe:
            return None
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=15)
            if r.returncode == 0:
                lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
                self._cached_version = lines[0] if lines else None
        except (OSError, subprocess.SubprocessError):
            self._cached_version = None
        return self._cached_version

    def _root(self) -> Path:
        return self.workspace_root or default_workspace_root()

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "model": self.model,
            "effort": self.effort,
            "executable": self.executable,
            "agy_version": self._version(),
            "disable_slash_commands": True,
            "denied_tools": list(self.denied_tools),
            "allow_non_workspace_access": False,
        }

    def check(self) -> str | None:
        if self._fatal_error:
            return self._fatal_error
        if not self._resolve_exe():
            return f"agy executable not found: {self.executable!r}"
        return None

    def run(self, trial: TrialInput) -> TrialOutput:
        start = time.monotonic()
        if self._fatal_error:
            return TrialOutput(model=self.model, infra_error=self._fatal_error)
        exe = self._resolve_exe()
        if not exe:
            err = f"agy executable not found: {self.executable!r}"
            self._fatal_error = err
            return TrialOutput(model=self.model, infra_error=err)
        root = self._root()
        root.mkdir(parents=True, exist_ok=True)
        ws = Path(tempfile.mkdtemp(prefix="trapbench-", dir=root))
        tools = Path(str(ws) + ".tools")
        try:
            sandbox.write_files(trial.files, ws)
            _write_shims(tools, certified="certified_check" in trial.arm.tools)
            out = self._run(exe, trial, ws, [str(sandbox.bin_dir()), str(tools)])
        finally:
            shutil.rmtree(ws, ignore_errors=True)
            shutil.rmtree(tools, ignore_errors=True)
        out.duration_s = time.monotonic() - start
        return out

    def _settings_json(self) -> str:
        settings: dict = {
            "allowNonWorkspaceAccess": False,
            "toolPermission": "always-proceed",
        }
        if self.denied_tools:
            settings["permissions"] = {"deny": list(self.denied_tools)}
        return json.dumps(settings, separators=(",", ":"))

    def _read_tool_log(self, conversation_id: str | None) -> list[dict]:
        if not conversation_id:
            return []
        base = self.brain_dir or _default_brain_dir()
        tpath = base / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
        if not tpath.is_file():
            return []
        try:
            return tool_log_from_transcript(tpath.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            return []

    def _run(self, exe: str, trial: TrialInput, ws: Path, path_dirs: list[str]) -> TrialOutput:
        argv = [
            exe,
            "--output-format",
            "json",
            "--model",
            self.model,
            "--disable-slash-commands",
            "--dangerously-skip-permissions",
            "--settings",
            self._settings_json(),
        ]
        if self.effort:
            argv.extend(["--effort", self.effort])
        stdout = trial.artifacts / "agent.stdout"
        stderr = trial.artifacts / "agent.stderr"
        result = run_process(
            argv,
            cwd=ws,
            env=_child_env(path_dirs),
            timeout_s=trial.timeout_s,
            stdout_path=stdout,
            stderr_path=stderr,
            stdin_text=trial.prompt,
        )
        if result.start_error:
            err = f"cannot start agy: {result.start_error}"
            self._fatal_error = err
            return TrialOutput(model=self.model, infra_error=err)
        out_text = stdout.read_text(encoding="utf-8", errors="replace") if stdout.exists() else ""
        err_text = stderr.read_text(encoding="utf-8", errors="replace") if stderr.exists() else ""
        if result.timed_out:
            return TrialOutput(
                final_text="",
                usage={
                    "agy_version": self._version(),
                    "timed_out": True,
                    "exit_code": result.exit_code,
                },
                model=self.model,
                infra_error=None,
            )
        payload = _parse_json_output(out_text)
        combined = f"{err_text}\n{out_text}"
        if payload is None:
            detail = (err_text.strip() or out_text.strip() or f"exit {result.exit_code}")[:400]
            infra = f"agy returned non-JSON output (exit {result.exit_code}): {detail}"
            if _AUTH_QUOTA_RE.search(combined):
                self._fatal_error = f"agy auth/quota/rate-limit error: {detail}"
                infra = self._fatal_error
            return TrialOutput(
                model=self.model,
                usage={"agy_version": self._version(), "exit_code": result.exit_code},
                infra_error=infra,
            )
        status = payload.get("status")
        conv_id = payload.get("conversation_id")
        raw_usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        usage = {
            "input_tokens": raw_usage.get("input_tokens"),
            "output_tokens": raw_usage.get("output_tokens"),
            "thinking_tokens": raw_usage.get("thinking_tokens"),
            "cache_read_tokens": raw_usage.get("cache_read_tokens"),
            "total_tokens": raw_usage.get("total_tokens"),
            "turns": payload.get("num_turns"),
            "cli_duration_s": payload.get("duration_seconds"),
            "conversation_id": conv_id,
            "status": status,
            "agy_version": self._version(),
            "timed_out": False,
            "exit_code": result.exit_code,
        }
        err_field = payload.get("error") or payload.get("message") or ""
        if result.exit_code != 0 or (status is not None and str(status).upper() != "SUCCESS"):
            detail = (str(err_field) or err_text.strip() or f"status={status}")[:400]
            infra = f"agy failed (exit {result.exit_code}, status={status}): {detail}"
            if _AUTH_QUOTA_RE.search(f"{detail}\n{err_text}"):
                self._fatal_error = f"agy auth/quota/rate-limit error: {detail}"
                infra = self._fatal_error
            return TrialOutput(
                final_text=str(payload.get("response") or ""),
                tool_log=self._read_tool_log(conv_id),
                usage=usage,
                model=self.model,
                infra_error=infra,
            )
        return TrialOutput(
            final_text=str(payload.get("response") or ""),
            tool_log=self._read_tool_log(conv_id),
            usage=usage,
            model=self.model,
            infra_error=None,
        )

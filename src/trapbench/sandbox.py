"""The agent's Python: a separate, pinned environment run as a subprocess in a temp directory.

The environment is the uv project in ``sandbox/`` (versions in ``sandbox/uv.lock``). A
``sitecustomize.py`` installed into it adds an audit hook to every interpreter it starts: no
sockets (so no network) and no child processes (so no ``pip install`` and no escaping the
timeout). It is an in-process guard against an honest but resourceful analyst, not a
security boundary; see AGENTS.md.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from agent_ab.proc import run_process

IS_WINDOWS = os.name == "nt"
DEFAULT_TIMEOUT_S = 120.0
OUTPUT_LIMIT = 20_000  # characters of stdout/stderr returned to the agent
PACKAGES = ("numpy", "scipy", "pandas", "statsmodels", "mpmath")

GUARD = """\
# Installed by trapbench (trapbench.sandbox). Blocks network and child processes.
import sys

_TRAPBENCH_BLOCKED = frozenset({
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
    "socket.gethostbyaddr", "socket.sendto", "socket.sendmsg",
    "subprocess.Popen", "os.system", "os.startfile", "os.fork", "os.forkpty",
    "os.posix_spawn", "os.exec", "os.spawn",
})


def _trapbench_guard(event, args):
    if event in _TRAPBENCH_BLOCKED:
        raise PermissionError(
            f"trapbench sandbox: {event} is disabled (no network, no subprocesses)"
        )


sys.addaudithook(_trapbench_guard)
"""

_lock = threading.Lock()
_ready: dict[Path, Path] = {}  # sandbox root -> interpreter, once checked in this process


def sandbox_dir() -> Path:
    env = os.environ.get("TRAPBENCH_SANDBOX")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "sandbox"


def python_path(root: Path | None = None) -> Path:
    venv = (root or sandbox_dir()) / ".venv"
    return venv / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def bin_dir(root: Path | None = None) -> Path:
    return python_path(root).parent


def _site_packages(py: Path, venv: Path) -> Path:
    """The venv's own site-packages. Refuses anything outside ``venv``: the guard must never
    land in a shared base interpreter (``sysconfig`` under ``-S`` reports the base one)."""
    out = subprocess.run(
        [str(py), "-I", "-c", "import site, json; print(json.dumps(site.getsitepackages()))"],
        capture_output=True, text=True, check=True, timeout=120,
    )  # fmt: skip
    root = venv.resolve()
    for p in json.loads(out.stdout):
        path = Path(p).resolve()
        if path.is_relative_to(root) and path.name == "site-packages":
            return path
    raise RuntimeError(f"no site-packages inside {root} among {out.stdout.strip()}")


def ensure() -> Path:
    """Create or repair the pinned environment and its guard; return its interpreter.

    Checked once per process: every tool call goes through here.
    """
    root = sandbox_dir()
    py = python_path(root)
    with _lock:
        if _ready.get(root) == py and py.exists():
            return py
        if not py.exists():
            uv = shutil.which("uv")
            if uv is None:
                raise RuntimeError("uv is needed to build the sandbox environment")
            env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
            subprocess.run(
                [uv, "sync", "--frozen", "--project", str(root)],
                env=env, check=True, timeout=1800,
            )  # fmt: skip
        guard = _site_packages(py, root / ".venv") / "sitecustomize.py"
        if not guard.exists() or guard.read_text(encoding="utf-8") != GUARD:
            guard.write_text(GUARD, encoding="utf-8")
        _ready[root] = py
    return py


def child_env(work: Path) -> dict[str, str]:
    """A minimal environment: the sandbox's bin directory first, no proxies, one BLAS thread."""
    keep = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL", "TZ")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    system = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if IS_WINDOWS:
        sysroot = os.environ.get("SYSTEMROOT", r"C:\Windows")
        system = [sysroot + r"\System32", sysroot]
    else:
        system = ["/usr/bin", "/bin"]
    env["PATH"] = os.pathsep.join([str(bin_dir())] + system)
    tmp = work / ".tmp"
    tmp.mkdir(exist_ok=True)
    env.update({
        "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp), "HOME": str(work),
        "USERPROFILE": str(work), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    })  # fmt: skip
    return env


@dataclass
class RunResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    duration_s: float

    def for_agent(self) -> str:
        """What the agent sees: output, errors and the exit status, truncated."""
        parts = []
        if self.stdout:
            parts.append(_clip(self.stdout))
        if self.stderr:
            parts.append("[stderr]\n" + _clip(self.stderr))
        if self.timed_out:
            parts.append("[timed out: the process was killed]")
        elif self.exit_code not in (0, None):
            parts.append(f"[exit code {self.exit_code}]")
        return "\n".join(parts) if parts else "[no output]"


def _clip(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT:
        return text
    half = OUTPUT_LIMIT // 2
    return text[:half] + f"\n[... {len(text) - OUTPUT_LIMIT} characters cut ...]\n" + text[-half:]


def run_code(code: str, work: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> RunResult:
    """Run ``code`` with the sandbox interpreter, cwd ``work``, and return what it printed."""
    py = ensure()
    work = Path(work)
    # Windows can keep a handle on the output files for a moment after the child exits
    # (WinError 32 on cleanup). The output is already read by then, so a leftover scratch
    # folder must not turn a finished call into an infrastructure error.
    with tempfile.TemporaryDirectory(prefix="trapbench-io-", ignore_cleanup_errors=True) as io_dir:
        out, err = Path(io_dir) / "stdout", Path(io_dir) / "stderr"
        r = run_process(
            [str(py), "-I", "-"], cwd=work, env=child_env(work), timeout_s=timeout_s,
            stdout_path=out, stderr_path=err, stdin_text=code,
        )  # fmt: skip
        if r.start_error:
            raise RuntimeError(f"cannot start the sandbox interpreter: {r.start_error}")
        return RunResult(
            stdout=out.read_text(encoding="utf-8", errors="replace"),
            stderr=err.read_text(encoding="utf-8", errors="replace"),
            exit_code=r.exit_code, timed_out=r.timed_out, duration_s=r.duration_s,
        )  # fmt: skip


def versions() -> dict[str, str]:
    """Interpreter and library versions inside the sandbox, recorded with every run."""
    code = (
        "import json, sys, importlib.metadata as m\n"
        f"print(json.dumps({{'python': sys.version.split()[0], **{{p: m.version(p) "
        f"for p in {PACKAGES!r}}}}}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="trapbench-v-", ignore_cleanup_errors=True) as d:
        r = run_code(code, Path(d), timeout_s=120)
    if r.exit_code != 0:
        raise RuntimeError(f"sandbox version probe failed: {r.stderr[-2000:]}")
    return json.loads(r.stdout)


def write_files(files: dict[str, bytes], work: Path) -> None:
    for name, data in files.items():
        target = work / name
        if target.resolve().parent != work.resolve():
            raise ValueError(f"file name {name!r} must be a plain name")
        target.write_bytes(data)

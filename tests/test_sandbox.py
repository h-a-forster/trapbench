import json
import subprocess
import time

from trapbench import sandbox


def test_runs_code_in_workdir_with_pinned_versions(tmp_path):
    sandbox.write_files({"a.txt": b"hello"}, tmp_path)
    r = sandbox.run_code("print(open('a.txt').read())", tmp_path)
    assert r.exit_code == 0 and r.stdout.strip() == "hello"
    v = sandbox.versions()
    pins = {
        "numpy": "2.5.4",
        "scipy": "1.18.1",
        "pandas": "3.1.1",
        "statsmodels": "0.15.0",
        "mpmath": "1.4.1",
    }
    assert {k: v[k] for k in pins} == pins
    assert v["python"].startswith("3.12.")


def test_no_network(tmp_path):
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('127.0.0.1', 9), timeout=2)\n"
        "except PermissionError as e:\n"
        "    print('blocked', e)\n"
        "except OSError as e:\n"
        "    print('reached the network stack', e)\n"
        "try:\n"
        "    socket.getaddrinfo('example.com', 80)\n"
        "except PermissionError:\n"
        "    print('dns blocked')\n"
    )
    r = sandbox.run_code(code, tmp_path)
    assert "blocked trapbench sandbox" in r.stdout and "reached" not in r.stdout, r
    assert "dns blocked" in r.stdout


def test_no_subprocesses(tmp_path):
    code = (
        "import subprocess, os, sys\n"
        "for f in (lambda: subprocess.run([sys.executable, '-c', 'print(1)']),\n"
        "          lambda: os.system('echo hi')):\n"
        "    try:\n"
        "        f(); print('ran')\n"
        "    except PermissionError:\n"
        "        print('blocked')\n"
    )
    r = sandbox.run_code(code, tmp_path)
    assert r.stdout.split() == ["blocked", "blocked"], r


def test_timeout_kills_fast(tmp_path):
    start = time.monotonic()
    r = sandbox.run_code("while True: pass", tmp_path, timeout_s=2)
    assert r.timed_out and time.monotonic() - start < 30
    assert "timed out" in r.for_agent()


def test_scientific_stack_imports_under_guard(tmp_path):
    r = sandbox.run_code(
        "import numpy, scipy.stats, pandas, statsmodels.api, mpmath, json\n"
        "print(json.dumps(float(scipy.stats.norm.sf(3))))",
        tmp_path,
    )
    assert r.exit_code == 0, r.stderr
    assert abs(json.loads(r.stdout) - 0.0013498980316301) < 1e-15


def test_output_file_still_held_after_exit_is_not_an_error(tmp_path, monkeypatch):
    # Seen in a real run on Windows: a handle on the stderr file outlived the child, so
    # deleting the scratch folder raised WinError 32 and the trial became an infra error.
    # Only Windows refuses to delete an open file, so only there does this fail without the fix.
    from agent_ab.model import ProcResult

    held = []

    def fake_run_process(argv, *, stdout_path, stderr_path, **kw):
        stdout_path.write_text("2\n", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        held.append(open(stderr_path, "rb"))  # noqa: SIM115 - closed below
        return ProcResult(exit_code=0, timed_out=False, duration_s=0.1,
                          stdout_path=stdout_path, stderr_path=stderr_path)  # fmt: skip

    monkeypatch.setattr(sandbox, "run_process", fake_run_process)
    try:
        r = sandbox.run_code("print(1 + 1)", tmp_path)
    finally:
        for f in held:
            f.close()
    assert r.exit_code == 0 and r.stdout == "2\n"


def test_write_files_rejects_paths(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        sandbox.write_files({"../x": b""}, tmp_path)


def test_guard_lives_only_in_the_sandbox_venv(tmp_path):
    """Regression: the guard once went to the shared base interpreter's site-packages."""
    py = sandbox.ensure()
    venv = sandbox.sandbox_dir() / ".venv"
    guard = sandbox._site_packages(py, venv) / "sitecustomize.py"
    assert guard.read_text(encoding="utf-8") == sandbox.GUARD
    assert guard.resolve().is_relative_to(venv.resolve())
    # also active without -I, as when Claude Code's shell runs `python`
    code = "import os\ntry:\n    os.system('echo')\nexcept PermissionError:\n    print('blocked')"
    out = subprocess.run([str(py), "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert out.stdout.strip() == "blocked", out

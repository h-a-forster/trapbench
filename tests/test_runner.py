import json

import pytest

from trapbench import report, runner
from trapbench.backends.base import TrialOutput
from trapbench.backends.naive import NaiveBackend

GRID = runner.Grid(families=("cmh_pvalue", "collinear_ols"), instances=1, seed=11)


class Flaky(NaiveBackend):
    """Fails its first trial with an infrastructure error."""

    def __init__(self):
        self.calls = 0

    def run(self, trial):
        self.calls += 1
        if self.calls == 1:
            return TrialOutput(infra_error="server down")
        return super().run(trial)


def test_run_resume_and_report(tmp_path):
    out = tmp_path / "run"
    lines = []
    counts = runner.run(out, GRID, Flaky(), progress=lines.append)
    assert counts == {"done_before": 0, "ok": 3, "error": 1, "stopped": False}
    recs = runner.load_records(out)
    assert len(recs) == 4 and recs[0]["status"] == "error"
    # rerun: only the failed trial runs again
    again = Flaky()
    again.calls = 1
    counts = runner.run(out, GRID, again, progress=lines.append)
    assert counts == {"done_before": 3, "ok": 1, "error": 0, "stopped": False}
    # a third run has nothing to do
    assert runner.run(out, GRID, NaiveBackend(), progress=lines.append)["ok"] == 0
    s = report.summarise(runner.load_records(out))
    assert s["ok"] == 4 and s["infra_errors"] == 0
    assert s["pooled"]["plain/trap"]["materially_wrong"] == 1.0
    assert s["pooled"]["plain/twin"]["materially_wrong"] == 0.0
    assert s["go"]["go"] is False  # 100% wrong on traps is a ceiling, not a go
    assert s["primaries"]["H1_trap_effect"]["mean_difference"] == 1.0
    assert s["primaries"]["H2_verify_helps"]["status"] == "not run"
    plan = json.loads((out / "plan.json").read_text())
    assert plan["seed"] == 11 and plan["sandbox"]["statsmodels"] == "0.15.0"
    assert (out / "trials" / recs[1]["trial_id"] / "tool_log.json").exists()
    res = report.write([out])
    assert (out / "report.md").exists() and res["pilot_go"] is False
    assert out.as_posix() in res["runs"]


def test_summarise_median_digits_uses_true_median_for_even_n():
    recs = [
        {
            "trial_id": f"t{i}",
            "status": "ok",
            "family": "cmh_pvalue",
            "variant": "trap",
            "arm": "plain",
            "materially_wrong": False,
            "parsed_answer": 1.0,
            "digits": d,
            "confidence": 90.0,
            "independent_check": False,
            "tool_calls": 1,
        }
        for i, d in enumerate([1.0, 2.0, 6.0, 8.0])
    ]
    s = report.summarise(recs)
    assert s["table"][0]["median_digits"] == pytest.approx(4.0)


def test_naive_work_folder_still_held_after_the_call_is_not_an_error(tmp_path, monkeypatch):
    # Windows can hold a file in the work folder for a moment after the sandbox child exits;
    # deleting the folder then raised WinError 32 and the trial became an infra error.
    # Only Windows refuses to delete an open file, so only there does this fail without the fix.
    from trapbench import arms, families, sandbox
    from trapbench.backends.base import TrialInput

    held = []

    def fake_run_code(code, work, timeout_s=None):
        held.append(open(work / "held.txt", "wb"))  # noqa: SIM115 - closed below
        return sandbox.RunResult("1.5\n", "", 0, False, 0.1)

    monkeypatch.setattr(sandbox, "run_code", fake_run_code)
    trap, _ = families.get("cmh_pvalue").generate(1, 0)
    arm = arms.get("plain")
    trial = TrialInput("t", "", trap.files, arm, tmp_path, instance=trap)
    try:
        out = NaiveBackend().run(trial)
    finally:
        for f in held:
            f.close()
    assert "ANSWER: 1.5" in out.final_text


def test_resume_refuses_a_different_grid(tmp_path):
    out = tmp_path / "run"
    runner.run(out, runner.Grid(("cmh_pvalue",), 1, seed=2), NaiveBackend(), progress=print)
    with pytest.raises(SystemExit):
        runner.run(out, runner.Grid(("cmh_pvalue",), 2, seed=2), NaiveBackend(), progress=print)
    with pytest.raises(SystemExit):
        runner.run(out, runner.Grid(("cmh_pvalue",), 1, seed=3), NaiveBackend(), progress=print)
    # A run never mixes two sandbox versions (AGENTS.md): resuming on another one is refused.
    plan_path = out / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["sandbox"]["numpy"] = "0.0.0"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(SystemExit, match="sandbox"):
        runner.run(out, runner.Grid(("cmh_pvalue",), 1, seed=2), NaiveBackend(), progress=print)


def test_go_rule():
    g = report.go_rule(
        {"plain/trap": {"materially_wrong": 0.5}, "plain/twin": {"materially_wrong": 0.05}}
    )
    assert g["go"] is True
    assert (
        report.go_rule(
            {"plain/trap": {"materially_wrong": 0.5}, "plain/twin": {"materially_wrong": 0.2}}
        )["go"]
        is False
    )
    assert (
        report.go_rule(
            {"plain/trap": {"materially_wrong": 0.95}, "plain/twin": {"materially_wrong": 0.0}}
        )["go"]
        is False
    )
    assert report.go_rule({})["go"] is None


class Dies(NaiveBackend):
    """The server goes away: every trial fails and check() reports it."""

    def run(self, trial):
        return TrialOutput(infra_error="connection refused")

    def check(self):
        return getattr(self, "dead", None)


def test_dead_backend_stops_the_run_instead_of_burning_trials(tmp_path):
    b = Dies()
    b.dead = None  # alive at the start-up check
    lines = []

    def progress(line):
        lines.append(line)
        b.dead = "server not reachable"

    counts = runner.run(tmp_path / "r", GRID, b, progress=progress)
    assert counts["error"] == 1 and counts["ok"] == 0 and counts["stopped"]
    assert len(runner.load_records(tmp_path / "r")) == 1
    assert lines[-1].startswith("stopping:")


class Leaky(NaiveBackend):
    """Reports and logs the machine's identity, the way `ls -la` and tracebacks do."""

    def describe(self):
        return {**super().describe(), "executable": r"C:\Users\Alice\bin\claude.exe"}

    def run(self, trial):
        out = super().run(trial)
        (trial.artifacts / "agent.stdout").write_text(
            r'{"cwd": "C:\\Users\\alice\\proj", "host": "WORKBOX-7"}'
            "\n"
            "-rw-r--r-- 1 alice 197609 15630 Nov 13 03:53 calibration.csv\n"
            "/c/Users/alice/projects/x /home/alice/y\n",
            encoding="utf-8",
        )
        out.tool_log.append(
            {
                "tool": "bash",
                "input": "ls -la",
                "output": r'File "C:\Users\alice\sandbox\.venv\x.py" on workbox-7',
            }
        )
        out.final_text = "Ran in C:/Users/alice/tmp; alicelike stays.\n" + out.final_text
        return out


def test_run_artifacts_are_redacted(tmp_path):
    from trapbench.redact import Redactor

    red = Redactor("alice", r"C:\Users\alice", ["WORKBOX-7"])
    out = tmp_path / "run"
    runner.run(out, runner.Grid(("cmh_pvalue",), 1, seed=4), Leaky(), progress=print,
               redactor=red)  # fmt: skip
    text = "\n".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file())
    assert "alice" not in text.replace("alicelike", "").lower()
    assert "workbox" not in text.lower()
    assert "<user>" in text and "<host>" in text and "~" in text and "alicelike" in text
    # the scored answer survives redaction
    assert all(r["parsed_answer"] is not None for r in runner.load_records(out))


def _recs(rates: dict[str, float], variant: str, arm: str = "plain", n: int = 10) -> list[dict]:
    return [{"family": f, "arm": arm, "variant": variant, "materially_wrong": i < round(r * n)}
            for f, r in rates.items() for i in range(n)]  # fmt: skip


def test_milestone2_go_rule_needs_breadth():
    from trapbench.families import NEW_FAMILIES

    zero = dict.fromkeys(NEW_FAMILIES, 0.0)
    twins = _recs(zero, "twin")
    three = {**zero, **dict.fromkeys(NEW_FAMILIES[:3], 0.5)}
    m2 = report.milestone2(_recs(three, "trap") + twins)
    assert m2["go"]["go"] is True and len(m2["go"]["broad_families"]) == 3
    # the same pooled rate carried by one family is not a go
    one = {**zero, NEW_FAMILIES[0]: 1.0, NEW_FAMILIES[1]: 0.5}
    m2 = report.milestone2(_recs(one, "trap") + twins)
    assert m2["go"]["trap_materially_wrong"] > 0.2 and m2["go"]["go"] is False
    assert m2["primaries"]["H2_verify_helps"]["status"] == "not run"
    # old families do not count
    assert report.milestone2(_recs({"cmh_pvalue": 0.5}, "trap")) is None

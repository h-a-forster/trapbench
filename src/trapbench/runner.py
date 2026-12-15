"""Run a grid of trials on one backend, resumably.

A run directory holds ``plan.json`` (seed, grid, backend, sandbox versions; written once),
``trials.jsonl`` (one line per finished attempt, appended and fsynced as each one ends) and
``trials/<trial_id>/`` (transcripts). Rerunning the same command skips trials that already
have an ``ok`` record and retries the ones that ended in an infrastructure error.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from trapbench import arms as arms_mod
from trapbench import families as fam_mod
from trapbench import sandbox, scoring
from trapbench.backends.base import Backend, TrialInput, TrialOutput
from trapbench.redact import Redactor, machine
from trapbench.task import Instance

PLAN_VERSION = 1
FINAL_TEXT_LIMIT = 4000


@dataclass(frozen=True)
class Grid:
    families: tuple[str, ...]
    instances: int
    arms: tuple[str, ...] = ("plain",)
    repeats: int = 1
    seed: int | None = None  # None: a fresh seed, recorded in plan.json

    def trials(self, seed: int) -> Iterator[tuple[str, str, int, str, str, int]]:
        """(trial_id, family, index, variant, arm, repeat), interleaved so that a partial run
        covers every family and both variants evenly."""
        for index in range(self.instances):
            for family in self.families:
                for variant in ("trap", "twin"):
                    for arm in self.arms:
                        for rep in range(self.repeats):
                            tid = f"{family}-{seed}-{index}-{variant}__{arm}__r{rep}"
                            yield tid, family, index, variant, arm, rep


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_records(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "trials.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut by a crash; its trial reruns
    return out


def latest(records: list[dict]) -> dict[str, dict]:
    """The last record per trial id."""
    return {r["trial_id"]: r for r in records}


def _plan(run_dir: Path, grid: Grid, backend: Backend, redactor: Redactor) -> dict:
    path = run_dir / "plan.json"
    desc = redactor.redact_obj(backend.describe())
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        want = {"families": list(grid.families), "instances": grid.instances,
                "arms": list(grid.arms), "repeats": grid.repeats}  # fmt: skip
        have = {k: plan[k] for k in want}
        if have != want:
            raise SystemExit(f"{path} has a different grid: {have} (asked {want})")
        if grid.seed is not None and grid.seed != plan["seed"]:
            raise SystemExit(f"{path} has seed {plan['seed']}, not {grid.seed}")
        for key in ("backend", "model"):
            if plan["backend"].get(key) != desc.get(key):
                raise SystemExit(f"{path} was run with {key}={plan['backend'].get(key)!r}")
        have_sandbox = sandbox.versions()
        if plan["sandbox"] != have_sandbox:
            raise SystemExit(
                f"{path} was run with sandbox {plan['sandbox']}, this one is {have_sandbox}"
            )
        return plan
    plan = {
        "version": PLAN_VERSION,
        "created": now(),
        "seed": grid.seed if grid.seed is not None else secrets.randbits(31),
        "families": list(grid.families),
        "instances": grid.instances,
        "arms": list(grid.arms),
        "repeats": grid.repeats,
        "backend": desc,
        "sandbox": sandbox.versions(),
    }
    plan = redactor.redact_obj(plan)
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


class _Writer:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def append(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def _record(plan, tid, inst: Instance, arm, rep, backend, out: TrialOutput, started) -> dict:
    sc = scoring.score(inst, out.final_text, out.tool_log)
    d = inst.answer.decision
    return {
        "trial_id": tid, "seed": plan["seed"], "instance_id": inst.id, "pair_id": inst.pair_id,
        "family": inst.family, "kind": inst.kind, "rule": inst.rule, "variant": inst.variant,
        "arm": arm, "repeat": rep, "backend": backend.name, "model": out.model,
        "status": "error" if out.infra_error else "ok", "infra_error": out.infra_error,
        "reference": inst.answer.text, "rtol": inst.answer.rtol,
        "threshold": d.threshold if d else None, "correct_decision": d.correct if d else None,
        **sc.to_dict(),
        "final_text_tail": out.final_text[-FINAL_TEXT_LIMIT:],
        "usage": out.usage, "duration_s": round(out.duration_s, 2),
        "started_at": started, "finished_at": now(), "files_digest": inst.files_digest(),
    }  # fmt: skip


def run(
    run_dir: Path,
    grid: Grid,
    backend: Backend,
    *,
    jobs: int = 1,
    timeout_s: float = 1800.0,
    progress: Callable[[str], None] = print,
    redactor: Redactor | None = None,
) -> dict:
    """Run every unfinished trial of ``grid``; return counts. Everything kept on disk passes
    through ``redactor`` (default: this machine's user, home directory and host name)."""
    redactor = redactor or machine()
    run_dir = Path(run_dir)
    problem = backend.check()
    if problem:
        raise SystemExit(f"backend not ready: {problem}")
    sandbox.ensure()
    plan = _plan(run_dir, grid, backend, redactor)
    seed = plan["seed"]
    done = {t for t, r in latest(load_records(run_dir)).items() if r.get("status") == "ok"}
    todo = [t for t in grid.trials(seed) if t[0] not in done]
    progress(f"run {run_dir}: seed {seed}, {len(done)} done, {len(todo)} to run")
    writer = _Writer(run_dir / "trials.jsonl")
    pairs: dict[tuple[str, int], tuple[Instance, Instance]] = {}
    pairs_lock = threading.Lock()
    counts = {"ok": 0, "error": 0}
    counts_lock = threading.Lock()
    down = threading.Event()  # the backend stopped answering: start no more trials

    def instance(family: str, index: int, variant: str) -> Instance:
        with pairs_lock:
            if (family, index) not in pairs:
                pairs[(family, index)] = fam_mod.get(family).generate(seed, index)
            trap, twin = pairs[(family, index)]
        return trap if variant == "trap" else twin

    def one(item) -> None:
        if down.is_set():
            return
        tid, family, index, variant, arm_name, rep = item
        inst = instance(family, index, variant)
        arm = arms_mod.get(arm_name)
        art = run_dir / "trials" / tid
        art.mkdir(parents=True, exist_ok=True)
        started = now()
        trial = TrialInput(
            trial_id=tid, prompt=arms_mod.build_prompt(inst, arm, backend.interface),
            files=inst.files, arm=arm, artifacts=art, timeout_s=timeout_s,
            instance=inst if backend.name == "naive" else None,
        )  # fmt: skip
        try:
            out = backend.run(trial)
        except Exception as e:  # a crash in our code or the backend is an infra error
            out = TrialOutput(infra_error=f"{type(e).__name__}: {e}")
        out.final_text = redactor.redact(out.final_text)
        out.tool_log = redactor.redact_obj(out.tool_log)
        out.infra_error = redactor.redact(out.infra_error) if out.infra_error else None
        redactor.redact_tree(art)  # what the backend wrote: transcripts, agent output
        (art / "final.txt").write_text(out.final_text, encoding="utf-8")
        (art / "tool_log.json").write_text(
            json.dumps(out.tool_log, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        rec = _record(plan, tid, inst, arm_name, rep, backend, out, started)
        writer.append(rec)
        with counts_lock:
            counts[rec["status"]] += 1
            done_now = sum(counts.values())
        mark = (
            "ERROR " + str(rec["infra_error"])[:120]
            if rec["status"] == "error"
            else (
                f"wrong={rec['materially_wrong']} digits={rec['digits']} conf={rec['confidence']} "
                f"check={rec['independent_check']} calls={rec['tool_calls']} {rec['duration_s']}s"
            )
        )
        progress(f"[{done_now}/{len(todo)}] {tid}: {mark}")
        if rec["status"] == "error":
            problem = backend.check()
            if problem:
                down.set()
                progress(f"stopping: backend not ready after an error: {problem}")

    if jobs <= 1:
        for item in todo:
            one(item)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(one, todo))
    return {"done_before": len(done), **counts, "stopped": down.is_set()}

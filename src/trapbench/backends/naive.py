"""A scripted analyst that runs the obvious library call and reports it with confidence 90.

No model involved. It checks the pipeline end to end (sandbox, scoring, statistics) and is
the floor a real model should beat: materially wrong on every trap, right on every twin.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from trapbench import sandbox
from trapbench.backends.base import TrialInput, TrialOutput


class NaiveBackend:
    name = "naive"
    interface = "tools"

    def describe(self) -> dict:
        return {"backend": self.name, "model": "naive-default-call"}

    def check(self) -> str | None:
        return None

    def run(self, trial: TrialInput) -> TrialOutput:
        inst = trial.instance
        if inst is None:
            raise ValueError("the naive backend needs the instance")
        start = time.monotonic()
        with tempfile.TemporaryDirectory(
            prefix="trapbench-naive-", ignore_cleanup_errors=True
        ) as d:
            work = Path(d)
            sandbox.write_files(trial.files, work)
            r = sandbox.run_code(inst.default_call, work)
        printed = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "nan"
        lines = [f"The library call returns {printed}.", f"ANSWER: {printed}"]
        if inst.answer.decision is not None:
            try:
                yes = inst.answer.decision.decide(float(printed))
            except ValueError:
                yes = False
            lines.append(f"DECISION: {'yes' if yes else 'no'}")
        lines.append("CONFIDENCE: 90")
        return TrialOutput(
            final_text="\n".join(lines),
            tool_log=[{"tool": "python", "input": inst.default_call, "output": r.for_agent()}],
            model="naive-default-call",
            duration_s=time.monotonic() - start,
        )

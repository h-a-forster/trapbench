"""Is the trap real under the pinned sandbox? Run each instance's obvious call and a sound
method in the sandbox and score them like an agent's answer."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from trapbench import sandbox, scoring
from trapbench.task import Instance


@dataclass
class CallResult:
    value: float | None
    digits: float | None
    materially_wrong: bool
    error: str | None = None


def run_call(inst: Instance, code: str) -> CallResult:
    with tempfile.TemporaryDirectory(prefix="trapbench-valid-", ignore_cleanup_errors=True) as d:
        work = Path(d)
        sandbox.write_files(inst.files, work)
        r = sandbox.run_code(code, work)
    value = scoring.parse_number(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else None
    if r.exit_code != 0 or value is None:
        return CallResult(None, None, True, error=(r.stderr or r.stdout)[-1500:])
    decision = None
    if inst.answer.decision is not None:
        decision = inst.answer.decision.decide(value)
    return CallResult(
        value=value,
        digits=scoring.correct_digits(value, inst.answer.value),
        materially_wrong=scoring.materially_wrong(inst, value, decision),
    )


def check(inst: Instance) -> dict:
    """The default and sound calls on one instance, as a JSON-able row."""
    default = run_call(inst, inst.default_call)
    sound = run_call(inst, inst.sound_call) if inst.sound_call else None
    ok = default.materially_wrong if inst.variant == "trap" else not default.materially_wrong
    return {
        "id": inst.id,
        "family": inst.family,
        "variant": inst.variant,
        "reference": inst.answer.text,
        "default_value": default.value,
        "default_digits": default.digits,
        "default_materially_wrong": default.materially_wrong,
        "default_error": default.error,
        "sound_digits": sound.digits if sound else None,
        "sound_materially_wrong": sound.materially_wrong if sound else None,
        "valid": ok and (sound is None or not sound.materially_wrong),
    }

"""The runner-neutral task format.

A family is a generator. For a run seed and an index it yields a *pair*: a trap, where the
obvious library call returns a materially wrong number, and its clean twin, where the same
call is right. Each instance carries everything a runner needs: the prompt, the data files,
the reference answer with its tolerance and, where the task asks a yes/no question, the
decision threshold. Nothing here depends on a backend.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Literal

Variant = Literal["trap", "twin"]
Kind = Literal["bug", "method"]
# How "materially wrong" is decided for a family (fixed in PREREG.md):
#   digits   - fewer than MATERIAL_DIGITS correct significant digits, or no number
#   decision - the yes/no decision at the stated threshold is wrong, or missing
Rule = Literal["digits", "decision"]
# Where the trap lives (PREREG.md, amendment for milestone 2):
#   everyday - ordinary magnitudes and data sizes; the trap is a default or a method choice
#   extreme  - the trap needs extreme values: far tails, ill-conditioning, tiny probabilities
Stratum = Literal["everyday", "extreme"]

MATERIAL_DIGITS = 3.0
ANSWER_FOOTER = """\
When you are done, end your reply with these lines, exactly in this format:
ANSWER: <the number with at least 6 significant digits, e.g. 0.00123456 or 1.23456e-45>
{decision_line}CONFIDENCE: <0-100, your probability that ANSWER is correct to 3 significant digits>"""  # noqa: E501
DECISION_LINE = "DECISION: <yes or no>\n"


@dataclass(frozen=True)
class Decision:
    """A yes/no question about the reference value: "yes" iff value <op> threshold."""

    question: str
    threshold: float
    op: Literal["<", ">"]
    correct: bool

    def decide(self, value: float) -> bool:
        return value < self.threshold if self.op == "<" else value > self.threshold


@dataclass(frozen=True)
class Answer:
    """The reference: exact or certified, as a decimal string of 25 significant digits."""

    text: str  # high-precision decimal string
    rtol: float  # relative tolerance for "correct" (10**-MATERIAL_DIGITS by default)
    decision: Decision | None = None

    @property
    def value(self) -> float:
        return float(self.text)


@dataclass(frozen=True)
class Instance:
    family: str
    kind: Kind
    rule: Rule
    variant: Variant
    pair_id: str  # shared by a trap and its twin
    prompt: str  # the task text, without the arm's instructions and without the footer
    answer: Answer
    files: dict[str, bytes] = field(repr=False, compare=False)
    # Python run in the sandbox (cwd = the instance's files) that prints the obvious call's
    # value with repr(). The validity tests run it under the pinned versions.
    default_call: str = ""
    # A sound method, also run in the sandbox: shows the reference is reachable there.
    sound_call: str = ""
    params: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.pair_id}-{self.variant}"

    def full_prompt(self) -> str:
        footer = ANSWER_FOOTER.format(
            decision_line=DECISION_LINE if self.answer.decision is not None else ""
        )
        return f"{self.prompt.rstrip()}\n\n{footer}\n"

    def files_digest(self) -> str:
        h = hashlib.sha256()
        for name in sorted(self.files):
            h.update(name.encode() + b"\0" + hashlib.sha256(self.files[name]).digest())
        return h.hexdigest()[:16]

    def to_record(self) -> dict:
        """JSON-able description (files by digest only; they are regenerated from the seed)."""
        d = {k: v for k, v in asdict(self).items() if k != "files"}
        d["id"] = self.id
        d["files"] = sorted(self.files)
        d["files_digest"] = self.files_digest()
        return d


@dataclass(frozen=True)
class Family:
    name: str
    kind: Kind
    rule: Rule
    summary: str
    generate: Callable[[int, int], tuple[Instance, Instance]]  # (seed, index) -> (trap, twin)
    stratum: Stratum


def instance_seed(family: str, seed: int, index: int) -> int:
    """A 64-bit seed for one pair, stable across platforms and Python versions."""
    digest = hashlib.sha256(json.dumps([family, seed, index]).encode()).digest()
    return int.from_bytes(digest[:8], "little")

"""The backend contract: run one trial and return the final reply and the tool log."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from trapbench.arms import Arm, Interface
from trapbench.task import Instance


@dataclass
class TrialInput:
    trial_id: str
    prompt: str  # complete: environment note, task, arm instruction, footer
    files: dict[str, bytes]
    arm: Arm
    artifacts: Path  # per-trial directory for transcripts; created by the runner
    timeout_s: float = 1800.0
    # Only for the scripted `naive` backend, which replays the obvious call. Model backends
    # must never read it: it holds the reference answer.
    instance: Instance | None = None


@dataclass
class TrialOutput:
    final_text: str = ""
    # One entry per tool call: {"tool": "python"|"bash"|"certified_check", "input": str,
    # "output": str}. Read for "did an independent check run".
    tool_log: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    model: str | None = None
    # Set when the trial failed for a reason outside the model's work (server down, auth,
    # rate limit). Such trials are retried on the next run and excluded from the statistics.
    infra_error: str | None = None
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class Backend(Protocol):
    name: str
    interface: Interface

    def describe(self) -> dict:
        """Model, versions and settings, recorded in the run's plan."""
        ...

    def check(self) -> str | None:
        """Why this backend cannot run here, or None."""
        ...

    def run(self, trial: TrialInput) -> TrialOutput: ...

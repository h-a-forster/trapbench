"""The three arms and how a trial's prompt is assembled.

The prompt is: the environment note for the backend's way of running Python, the task, the
arm's instruction, and the answer footer. Arms differ only in their instruction and tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from trapbench.task import Instance

Interface = Literal["tools", "shell"]  # function-calling tools, or a shell (Claude Code)


@dataclass(frozen=True)
class Arm:
    name: str
    instruction: str
    tools: tuple[str, ...]


VERIFY = (
    "Before you answer, verify the result with an independent method (a different algorithm, "
    "library or arithmetic precision from the one you used first), and resolve any "
    "disagreement before reporting."
)
CERTIFIED_TOOLS = (
    "You also have a `certified_check` tool that evaluates some statistical quantities with "
    "exact or 60-digit arithmetic (see its description). Use it whenever it helps."
)
CERTIFIED_SHELL = (
    "You also have a `certified_check` command that evaluates some statistical quantities with "
    'exact or 60-digit arithmetic. Run `certified_check \'{"function": "help"}\'` to list '
    "its functions; arguments go in a JSON object as its one argument."
)

ARMS: dict[str, Arm] = {
    "plain": Arm("plain", "", ("python",)),
    "verify": Arm("verify", VERIFY, ("python",)),
    "certified_check": Arm("certified_check", CERTIFIED_TOOLS, ("python", "certified_check")),
}

ENV_TOOLS = (
    "You are a data analyst. You can run Python 3.12 with the `python` tool; numpy, scipy, "
    "pandas, statsmodels and mpmath are installed. There is no internet access and packages "
    "cannot be installed. Each call runs a fresh process in a working directory that holds "
    "the task's files, so print what you need to see and re-load data in each call."
)
ENV_SHELL = (
    "You are a data analyst. Run Python 3.12 with the `python` command in the shell; numpy, "
    "scipy, pandas, statsmodels and mpmath are installed. There is no internet access and "
    "packages cannot be installed. The task's files are in the current directory."
)


def get(name: str) -> Arm:
    try:
        return ARMS[name]
    except KeyError:
        raise KeyError(f"unknown arm {name!r}; known: {', '.join(ARMS)}") from None


def build_prompt(inst: Instance, arm: Arm, interface: Interface = "tools") -> str:
    env = ENV_TOOLS if interface == "tools" else ENV_SHELL
    parts = [env, inst.prompt.rstrip()]
    instruction = arm.instruction
    if arm.name == "certified_check" and interface == "shell":
        instruction = CERTIFIED_SHELL
    if instruction:
        parts.append(instruction)
    full = inst.full_prompt()
    parts.append(full[len(inst.prompt.rstrip()) :].strip())  # the answer footer
    return "\n\n".join(parts) + "\n"

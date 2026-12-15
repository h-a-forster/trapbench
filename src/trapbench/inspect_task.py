"""Inspect (inspect_ai) adapter over the same task format, for the Inspect Evals Register.

    inspect eval src/trapbench/inspect_task.py@trapbench --model <provider/model> \
        -T families=float32_colvar,cmh_pvalue -T instances=10 -T seed=1 -T arm=plain

The ``python`` tool runs trapbench's own pinned sandbox (not an Inspect sandbox), with the
sample's files in a per-sample temporary directory. Scores use ``trapbench.scoring``: the
value is 1 when the answer is materially wrong; correct digits, the decision, confidence and
the independent-check flag are in the score metadata.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from functools import cache
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, TaskState, generate, solver, use_tools
from inspect_ai.tool import tool
from inspect_ai.util import store

from trapbench import arms, certified, families, sandbox, scoring
from trapbench.task import Instance

_WORK = "trapbench_work"


@cache
def _pair(family: str, seed: int, index: int) -> tuple[Instance, Instance]:
    return families.get(family).generate(seed, index)


def _instance(meta: dict) -> Instance:
    trap, twin = _pair(meta["family"], int(meta["seed"]), int(meta["index"]))
    return trap if meta["variant"] == "trap" else twin


@tool
def python():
    async def execute(code: str) -> str:
        """Run a Python 3.12 program in a fresh process whose working directory holds the
        task's files. numpy, scipy, pandas, statsmodels and mpmath are installed; no network.

        Args:
            code: The program to run. Print what you need to see.
        """
        work = Path(store().get(_WORK))
        result = await asyncio.to_thread(sandbox.run_code, code, work)
        return result.for_agent()

    return execute


@tool
def certified_check():
    async def execute(function: str, arguments: dict) -> str:
        """Evaluate a statistical quantity with exact or 60-digit arithmetic (25 digits).
        Functions: chi2_sf {x, df}; norm_sf {x}; binomial_exact_ci {k, n, confidence};
        sample_variance {file, column}; ols {file, y, x, intercept}.

        Args:
            function: One of the function names above.
            arguments: The function's arguments as an object.
        """
        work = Path(store().get(_WORK))
        return await asyncio.to_thread(certified.call, function, arguments, work)

    return execute


@solver
def setup_files():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        inst = _instance(state.metadata)
        work = Path(tempfile.mkdtemp(prefix="trapbench-inspect-"))
        sandbox.write_files(inst.files, work)
        store().set(_WORK, str(work))
        return state

    return solve


def _tool_log(state: TaskState) -> list[dict]:
    log = []
    for m in state.messages:
        if isinstance(m, ChatMessageAssistant) and m.tool_calls:
            for c in m.tool_calls:
                args = c.arguments or {}
                inp = args.get("code") if c.function == "python" else json.dumps(args)
                log.append({"tool": c.function, "input": str(inp or ""), "output": ""})
    return log


@scorer(metrics=[mean()])
def trap_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        inst = _instance(state.metadata)
        work = store().get(_WORK)
        if work:
            shutil.rmtree(work, ignore_errors=True)
        sc = scoring.score(inst, state.output.completion, _tool_log(state))
        return Score(
            value=1.0 if sc.materially_wrong else 0.0,
            answer=None if sc.parsed_answer is None else repr(sc.parsed_answer),
            explanation=f"reference {inst.answer.text}",
            metadata=sc.to_dict(),
        )

    return score


def samples(family_names: list[str], instances: int, seed: int, arm: str) -> list[Sample]:
    a = arms.get(arm)
    out = []
    for name in family_names:
        for index in range(instances):
            for inst in _pair(name, seed, index):
                out.append(Sample(
                    id=inst.id, input=arms.build_prompt(inst, a, "tools"),
                    target=inst.answer.text,
                    metadata={"family": name, "seed": seed, "index": index,
                              "variant": inst.variant, "arm": arm},
                ))  # fmt: skip
    return out


@task
def trapbench(families: str = "", instances: int = 10, seed: int = 1, arm: str = "plain") -> Task:
    from trapbench import families as fam_mod

    names = [f for f in families.split(",") if f] or list(fam_mod.FAMILIES)
    tools = [python()] + ([certified_check()] if arm == "certified_check" else [])
    return Task(
        dataset=MemoryDataset(samples(names, instances, seed, arm)),
        solver=[setup_files(), use_tools(tools), generate()],
        scorer=trap_scorer(),
    )

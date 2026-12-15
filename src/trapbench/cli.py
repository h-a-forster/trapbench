"""trapbench command line: validate, run, report, sandbox, show, redact."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

from trapbench import arms, families, report, runner, sandbox, validity


def _backend(a: argparse.Namespace):
    if a.backend == "naive":
        from trapbench.backends.naive import NaiveBackend

        return NaiveBackend()
    if a.backend == "openai":
        from trapbench.backends.openai_chat import OpenAIChatBackend

        if not a.model:
            raise SystemExit("--model is required for the openai backend")
        sampling = json.loads(a.sampling) if a.sampling else {}
        key = os.environ.get(a.api_key_env) if a.api_key_env else None
        return OpenAIChatBackend(a.base_url, a.model, api_key=key, max_steps=a.max_steps,
                                 max_tokens=a.max_tokens, sampling=sampling)  # fmt: skip
    if a.backend == "claude-code":
        from trapbench.backends.claude_code import ClaudeCodeBackend

        if not a.model:
            raise SystemExit("--model is required for the claude-code backend")
        return ClaudeCodeBackend(
            a.model, executable=a.claude_executable, effort=a.effort, max_turns=a.max_turns,
            max_budget_usd=a.max_budget_usd,
        )  # fmt: skip
    if a.backend == "agy-cli":
        from trapbench.backends.agy_cli import AgyCliBackend

        if not a.model:
            raise SystemExit("--model is required for the agy-cli backend")
        return AgyCliBackend(a.model, executable=a.agy_executable, effort=a.effort)
    raise SystemExit(f"unknown backend {a.backend!r}")


def _families(text: str | None) -> tuple[str, ...]:
    names = tuple(text.split(",")) if text else tuple(families.FAMILIES)
    for n in names:
        families.get(n)
    return names


def cmd_validate(a) -> int:
    rows = []
    for name in _families(a.families):
        fam = families.get(name)
        for index in range(a.instances):
            for inst in fam.generate(a.seed, index):
                row = validity.check(inst)
                rows.append(row)
                print(f"{row['id']}: default digits {row['default_digits']}, "
                      f"materially wrong {row['default_materially_wrong']}, sound digits "
                      f"{row['sound_digits']}, valid {row['valid']}", flush=True)  # fmt: skip
    print()
    print(
        "| family | trap: default wrong | twin: default right | sound right | "
        "trap default digits (median) | twin default digits (median) |"
    )
    print("|---|---|---|---|---|---|")
    for name in _families(a.families):
        tr = [r for r in rows if r["family"] == name and r["variant"] == "trap"]
        tw = [r for r in rows if r["family"] == name and r["variant"] == "twin"]
        med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
        print(f"| {name} | {sum(r['default_materially_wrong'] for r in tr)}/{len(tr)} | "
              f"{sum(not r['default_materially_wrong'] for r in tw)}/{len(tw)} | "
              f"{sum(r['sound_materially_wrong'] is False for r in tr + tw)}/{len(tr + tw)} | "
              f"{med([r['default_digits'] or 0 for r in tr]):.1f} | "
              f"{med([r['default_digits'] or 0 for r in tw]):.1f} |")  # fmt: skip
    if a.out:
        Path(a.out).write_text(
            json.dumps({"seed": a.seed, "sandbox": sandbox.versions(), "rows": rows}, indent=1)
            + "\n",
            encoding="utf-8",
        )
    return 0 if all(r["valid"] for r in rows) else 1


def cmd_run(a) -> int:
    grid = runner.Grid(families=_families(a.families), instances=a.instances,
                       arms=tuple(a.arms.split(",")), repeats=a.repeats, seed=a.seed)  # fmt: skip
    for arm in grid.arms:
        arms.get(arm)
    counts = runner.run(Path(a.out), grid, _backend(a), jobs=a.jobs, timeout_s=a.timeout)
    s = report.write([Path(a.out)])
    print(json.dumps(counts))
    print((Path(a.out) / "report.md").read_text(encoding="utf-8"))
    return 0 if counts["error"] == 0 and s is not None else 1


def cmd_report(a) -> int:
    res = report.write([Path(d) for d in a.runs], Path(a.out) if a.out else None)
    for d in a.runs:
        print((Path(d) / "report.md").read_text(encoding="utf-8"))
    print(f"Pilot go across runs: {res['pilot_go']}")
    return 0


def cmd_sandbox(a) -> int:
    print(sandbox.ensure())
    print(json.dumps(sandbox.versions(), indent=2))
    return 0


def cmd_show(a) -> int:
    trap, twin = families.get(a.family).generate(a.seed, a.index)
    inst = trap if a.variant == "trap" else twin
    print(arms.build_prompt(inst, arms.get(a.arm), a.interface))
    if a.reference:
        print("--- reference:", inst.answer.text, inst.answer.decision)
    return 0


def cmd_redact(a) -> int:
    from trapbench.redact import Redactor, machine

    reds = [machine()]
    if a.user or a.home or a.host:
        reds.append(Redactor(a.user, a.home, a.host))
    for d in a.dirs:
        changed = {p for r in reds for p in sorted(Path(d).rglob("*"))
                   if p.is_file() and r.redact_file(p)}  # fmt: skip
        print(f"{d}: {len(changed)} files rewritten")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trapbench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="prove each trap is real under the pinned sandbox")
    v.add_argument("--seed", type=int, default=20261113)
    v.add_argument("--instances", type=int, default=3)
    v.add_argument("--families")
    v.add_argument("--out")
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("run", help="run trials (resumable)")
    r.add_argument(
        "--backend", choices=["naive", "openai", "claude-code", "agy-cli"], required=True
    )
    r.add_argument("--model")
    r.add_argument("--out", required=True, help="run directory")
    r.add_argument("--families", help="comma-separated (default: all)")
    r.add_argument("--instances", type=int, default=10)
    r.add_argument("--arms", default="plain")
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--seed", type=int, help="default: fresh, recorded in plan.json")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--timeout", type=float, default=1800.0, help="seconds per trial")
    r.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    r.add_argument("--api-key-env", help="environment variable holding the API key")
    r.add_argument("--sampling", help='JSON merged into each request, e.g. {"temperature":0.6}')
    r.add_argument("--max-steps", type=int, default=16)
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--claude-executable", default="claude")
    r.add_argument("--agy-executable", default="agy")
    r.add_argument("--effort")
    r.add_argument("--max-turns", type=int, default=30)
    r.add_argument("--max-budget-usd", type=float, default=0.5)
    r.set_defaults(func=cmd_run)

    rp = sub.add_parser("report", help="summaries and the pilot go rule")
    rp.add_argument("runs", nargs="+")
    rp.add_argument("--out")
    rp.set_defaults(func=cmd_report)

    s = sub.add_parser("sandbox", help="build or repair the pinned sandbox; print versions")
    s.set_defaults(func=cmd_sandbox)

    sh = sub.add_parser("show", help="print a trial's prompt")
    sh.add_argument("family")
    sh.add_argument("--seed", type=int, default=1)
    sh.add_argument("--index", type=int, default=0)
    sh.add_argument("--variant", choices=["trap", "twin"], default="trap")
    sh.add_argument("--arm", default="plain")
    sh.add_argument("--interface", choices=["tools", "shell"], default="tools")
    sh.add_argument("--reference", action="store_true")
    sh.set_defaults(func=cmd_show)

    rd = sub.add_parser(
        "redact",
        help="remove user, home and host names from run directories "
        "(runs are redacted as they are written; this scrubs older ones)",
    )
    rd.add_argument("dirs", nargs="+")
    rd.add_argument("--user", help="another user name to remove, besides this machine's")
    rd.add_argument("--home", help="another home directory to remove")
    rd.add_argument("--host", action="append", default=[], help="another host name (repeatable)")
    rd.set_defaults(func=cmd_redact)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())

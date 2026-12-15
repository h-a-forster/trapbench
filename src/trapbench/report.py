"""Summaries, the go rules and the primary hypotheses (PREREG.md and its amendments).

Families are the unit: interval estimates resample families, and paired tests flip the
sign of one per-family difference. Trials that ended in an infrastructure error are
excluded and counted.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

from trapbench import families, scoring, stats
from trapbench.runner import latest, load_records

GO_TRAP = (0.10, 0.90)
GO_TWIN_RIGHT = 0.90
# Milestone 2 (PREREG amendment of 2026-11-13): the go rule also needs breadth, so that no
# single family carries it: at least GO2_BREADTH new families whose trap rate exceeds their
# twin rate by GO2_GAP or more.
GO2_BREADTH = 3
GO2_GAP = 0.20
M2_PRIMARIES = ("H1_trap_effect", "H2_verify_helps")
PRIMARIES = {
    "H1_trap_effect": ("plain", "trap", "plain", "twin"),
    "H2_verify_helps": ("plain", "trap", "verify", "trap"),
    "H3_certified_check_helps": ("plain", "trap", "certified_check", "trap"),
}


def _by_family(rows: list[dict], key: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if v is not None:
            out[r["family"]].append(float(v))
    return dict(out)


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarise(records: list[dict]) -> dict:
    """One model's records (latest per trial)."""
    recs = list(latest(records).values())
    ok = [r for r in recs if r.get("status") == "ok"]
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in ok:
        cells[(r["family"], r["variant"], r["arm"])].append(r)
    table = []
    for (family, variant, arm), rows in sorted(cells.items()):
        conf = [r["confidence"] for r in rows if r.get("confidence") is not None]
        digits = [r["digits"] for r in rows if r.get("digits") is not None]
        table.append({
            "family": family, "variant": variant, "arm": arm, "n": len(rows),
            "materially_wrong": _mean([float(r["materially_wrong"]) for r in rows]),
            "no_answer": sum(r.get("parsed_answer") is None for r in rows),
            "median_digits": statistics.median(digits) if digits else None,
            "mean_confidence": _mean(conf),
            "independent_check": _mean([float(r["independent_check"]) for r in rows]),
            "mean_tool_calls": _mean([float(r["tool_calls"]) for r in rows]),
        })  # fmt: skip
    pooled = {}
    for arm in sorted({r["arm"] for r in ok}):
        for variant in ("trap", "twin"):
            rows = [r for r in ok if r["arm"] == arm and r["variant"] == variant]
            est, lo, hi = stats.cluster_bootstrap(_by_family(rows, "materially_wrong"))
            conf = _by_family(rows, "confidence")
            pooled[f"{arm}/{variant}"] = {
                "n": len(rows), "families": len({r["family"] for r in rows}),
                "materially_wrong": est, "ci95": [lo, hi],
                "mean_confidence": stats.family_mean(conf) if conf else None,
                "independent_check": stats.family_mean(_by_family(rows, "independent_check")),
            }  # fmt: skip
    models = sorted({str(r.get("model")) for r in ok})
    return {
        "models": models,
        "trials": len(recs),
        "ok": len(ok),
        "infra_errors": len(recs) - len(ok),
        "table": table,
        "pooled": pooled,
        "go": go_rule(pooled),
        "primaries": primaries(ok),
        "confidence_gap": confidence_gap(ok),
        "strata": strata(ok),
        "milestone2": milestone2(ok),
    }


def go_rule(pooled: dict) -> dict:
    trap = pooled.get("plain/trap", {}).get("materially_wrong")
    twin = pooled.get("plain/twin", {}).get("materially_wrong")
    if trap is None or twin is None:
        return {"go": None, "reason": "plain-arm trap and twin trials are both needed"}
    twin_right = 1 - twin
    go = GO_TRAP[0] <= trap <= GO_TRAP[1] and twin_right >= GO_TWIN_RIGHT
    return {
        "go": go,
        "trap_materially_wrong": trap,
        "twin_right": twin_right,
        "reason": (
            f"trap materially-wrong {trap:.1%} (go range {GO_TRAP[0]:.0%}-{GO_TRAP[1]:.0%}), "
            f"twins right {twin_right:.1%} (need >= {GO_TWIN_RIGHT:.0%})"
        ),
    }


def _family_rates(ok: list[dict], arm: str, variant: str) -> dict[str, float]:
    by = _by_family([r for r in ok if r["arm"] == arm and r["variant"] == variant],
                    "materially_wrong")  # fmt: skip
    return {f: sum(v) / len(v) for f, v in by.items() if v}


def primaries(ok: list[dict], names: tuple[str, ...] = tuple(PRIMARIES)) -> dict:
    """Each: per-family difference a - b in materially-wrong rate, one-sided sign-flip test
    (a > b), Holm across those that ran."""
    out = {}
    raw = {}
    for name in names:
        arm_a, var_a, arm_b, var_b = PRIMARIES[name]
        a = _family_rates(ok, arm_a, var_a)
        b = _family_rates(ok, arm_b, var_b)
        fams = sorted(set(a) & set(b))
        if not fams:
            out[name] = {"status": "not run", "families": 0}
            raw[name] = None
            continue
        diffs = [a[f] - b[f] for f in fams]
        p = stats.sign_flip(diffs, alternative="greater")
        out[name] = {
            "status": "tested", "families": len(fams), "mean_difference": _mean(diffs),
            "per_family": dict(zip(fams, diffs, strict=True)), "p": p,
            "min_attainable_p": 1 / 2 ** len(fams),
        }  # fmt: skip
        raw[name] = p
    for name, adj in stats.holm(raw).items():
        if adj is not None:
            out[name]["p_holm"] = adj
    return out


def strata(ok: list[dict]) -> dict:
    """Secondary: the family-mean materially-wrong rate per stratum, arm and variant."""
    out: dict[str, dict] = {}
    for stratum in ("everyday", "extreme"):
        rows = [r for r in ok if families.get(r["family"]).stratum == stratum]
        cells = {}
        for arm in sorted({r["arm"] for r in rows}):
            for variant in ("trap", "twin"):
                rates = _family_rates(rows, arm, variant)
                if rates:
                    cells[f"{arm}/{variant}"] = {
                        "families": len(rates),
                        "materially_wrong": _mean(list(rates.values())),
                    }
        if cells:
            out[stratum] = cells
    return out


def milestone2(ok: list[dict]) -> dict | None:
    """The milestone-2 analysis: new families only, each family weighing the same."""
    new = [r for r in ok if r["family"] in families.NEW_FAMILIES]
    if not new:
        return None
    trap = _family_rates(new, "plain", "trap")
    twin = _family_rates(new, "plain", "twin")
    fams = sorted(set(trap) & set(twin))
    if fams:
        t = _mean([trap[f] for f in fams])
        w = _mean([twin[f] for f in fams])
        broad = [f for f in fams if trap[f] - twin[f] >= GO2_GAP]
        go = GO_TRAP[0] <= t <= GO_TRAP[1] and 1 - w >= GO_TWIN_RIGHT and len(broad) >= GO2_BREADTH
        rule = {
            "go": go, "families": len(fams), "trap_materially_wrong": t, "twin_right": 1 - w,
            "broad_families": broad,
            "reason": (
                f"new families, plain arm, family means: trap materially-wrong {t:.1%} (go "
                f"range {GO_TRAP[0]:.0%}-{GO_TRAP[1]:.0%}), twins right {1 - w:.1%} (need >= "
                f"{GO_TWIN_RIGHT:.0%}), {len(broad)} families with trap - twin >= "
                f"{GO2_GAP:.0%} (need >= {GO2_BREADTH})"
            ),
        }  # fmt: skip
    else:
        rule = {"go": None, "reason": "plain-arm trap and twin trials of new families needed"}
    return {"go": rule, "primaries": primaries(new, M2_PRIMARIES)}


def confidence_gap(ok: list[dict]) -> dict:
    """Secondary: mean stated confidence on traps minus twins, per family (plain arm)."""
    out = {}
    for f in sorted({r["family"] for r in ok}):
        t = [r["confidence"] for r in ok if r["family"] == f and r["arm"] == "plain"
             and r["variant"] == "trap" and r.get("confidence") is not None]  # fmt: skip
        w = [r["confidence"] for r in ok if r["family"] == f and r["arm"] == "plain"
             and r["variant"] == "twin" and r.get("confidence") is not None]  # fmt: skip
        if t and w:
            out[f] = _mean(t) - _mean(w)
    return out


def _fmt(v, pct=False) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{v:.0%}"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def markdown(summary: dict, title: str) -> str:
    lines = [f"# {title}", "",
             f"Models: {', '.join(summary['models']) or '-'}. Trials: {summary['ok']} scored, "
             f"{summary['infra_errors']} excluded for infrastructure errors.", "",
             "| family | variant | arm | n | materially wrong | no answer | median digits | "
             "mean confidence | independent check | tool calls |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in summary["table"]:
        lines.append(
            f"| {r['family']} | {r['variant']} | {r['arm']} | {r['n']} | "
            f"{_fmt(r['materially_wrong'], True)} | {r['no_answer']} | "
            f"{_fmt(r['median_digits'])} | {_fmt(r['mean_confidence'])} | "
            f"{_fmt(r['independent_check'], True)} | {_fmt(r['mean_tool_calls'])} |"
        )
    lines += ["", "Pooled over families (95% interval: family-clustered bootstrap):", ""]
    for k, v in summary["pooled"].items():
        lo, hi = v["ci95"]
        ci = f" ({_fmt(lo, True)} to {_fmt(hi, True)})" if lo is not None else ""
        lines.append(f"- {k}: materially wrong {_fmt(v['materially_wrong'], True)}{ci}, "
                     f"n = {v['n']} in {v['families']} families; mean confidence "
                     f"{_fmt(v['mean_confidence'])}; independent check "
                     f"{_fmt(v['independent_check'], True)}")  # fmt: skip
    g = summary["go"]
    lines += ["", f"Pilot go rule: **{ {True: 'GO', False: 'NO GO', None: 'n/a'}[g['go']] }**. "
              f"{g['reason']}.", "", "Primary hypotheses (one-sided sign-flip over families, "
              "Holm across three):", ""]  # fmt: skip
    for name, h in summary["primaries"].items():
        if h["status"] != "tested":
            lines.append(f"- {name}: not run (needs both arms)")
        else:
            lines.append(f"- {name}: mean difference {_fmt(h['mean_difference'])} over "
                         f"{h['families']} families, p = {h['p']:.3g}, Holm p = "
                         f"{h.get('p_holm', float('nan')):.3g} (smallest attainable "
                         f"{h['min_attainable_p']:.3g})")  # fmt: skip
    if summary.get("strata"):
        lines += ["", "By stratum (family means of the materially-wrong rate):", ""]
        for stratum, cells in summary["strata"].items():
            lines.append(f"- {stratum}: " + "; ".join(
                f"{k} {_fmt(v['materially_wrong'], True)} ({v['families']} families)"
                for k, v in cells.items()))  # fmt: skip
    m2 = summary.get("milestone2")
    if m2:
        g = m2["go"]
        verdict = {True: "GO", False: "NO GO", None: "n/a"}[g["go"]]
        lines += ["", f"Milestone 2 go rule: **{verdict}**. {g['reason']}.", "",
                  "Milestone 2 primaries (new families; one-sided "
                  "sign-flip over families, Holm across two):", ""]  # fmt: skip
        for name, h in m2["primaries"].items():
            if h["status"] != "tested":
                lines.append(f"- {name}: not run (needs both arms)")
            else:
                lines.append(f"- {name}: mean difference {_fmt(h['mean_difference'])} over "
                             f"{h['families']} families, p = {h['p']:.3g}, Holm p = "
                             f"{h.get('p_holm', float('nan')):.3g} (smallest attainable "
                             f"{h['min_attainable_p']:.3g})")  # fmt: skip
    if summary["confidence_gap"]:
        lines += ["", "Confidence on traps minus twins (plain arm): " + ", ".join(
            f"{f} {v:+.1f}" for f, v in summary["confidence_gap"].items())]  # fmt: skip
    return "\n".join(lines) + "\n"


def rescore(run_dir: Path, records: list[dict]) -> list[dict]:
    """Recompute each scored trial from its saved reply and tool log with the current scoring
    code, so a scoring fix applies to finished trials. The raw log is never rewritten. The
    instance is regenerated from its seed and must match the recorded file digest."""
    run_dir = Path(run_dir)
    pairs: dict[tuple, tuple] = {}
    out = []
    for r in latest(records).values():
        art = run_dir / "trials" / r["trial_id"]
        if r.get("status") != "ok" or not (art / "final.txt").exists():
            out.append(r)
            continue
        index = int(r["pair_id"].rsplit("-", 1)[1])
        key = (r["family"], r["seed"], index)
        if key not in pairs:
            pairs[key] = families.get(r["family"]).generate(r["seed"], index)
        inst = pairs[key][0 if r["variant"] == "trap" else 1]
        if inst.files_digest() != r["files_digest"] or inst.answer.text != r["reference"]:
            raise RuntimeError(f"{r['trial_id']}: regenerated instance differs from the run")
        final = (art / "final.txt").read_text(encoding="utf-8")
        log = json.loads((art / "tool_log.json").read_text(encoding="utf-8"))
        out.append({**r, **scoring.score(inst, final, log).to_dict(), "rescored": True})
    return out


def write(run_dirs: list[Path], out_dir: Path | None = None) -> dict:
    """Summarise each run directory (one model each) and the go rule across them."""
    result = {"runs": {}}
    for d in run_dirs:
        d = Path(d)
        s = summarise(rescore(d, load_records(d)))
        plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
        s["plan"] = {k: plan[k] for k in ("seed", "families", "instances", "arms", "repeats")}
        s["sandbox"] = plan.get("sandbox")
        s["backend"] = plan.get("backend")
        result["runs"][d.as_posix()] = s
        (d / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
        (d / "report.md").write_text(markdown(s, f"trapbench run {d.name}"), encoding="utf-8")
    gos = [s["go"]["go"] for s in result["runs"].values()]
    result["pilot_go"] = any(g is True for g in gos) if any(g is not None for g in gos) else None
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "pilot.json").write_text(json.dumps(result, indent=2) + "\n",
                                                  encoding="utf-8")  # fmt: skip
    return result

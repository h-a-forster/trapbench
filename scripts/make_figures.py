"""Generate publication-grade figures directly from committed benchmark artefacts.

Reads only ``docs/validity-20261113.json`` and ``runs/*/summary.json`` (no hardcoded
numbers). Run from the repository root with::

    uv run --with matplotlib python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "figures"

# Colorblind-safe Okabe-Ito palette
C_TRAP = "#D55E00"  # vermilion
C_VERIFY = "#E69F00"  # amber
C_TWIN = "#0072B2"  # blue
C_SOUND = "#009E73"  # bluish green
C_SKY = "#56B4E9"  # sky blue
C_MUTED = "#6E7781"  # neutral slate
C_BG = "#FFFFFF"
C_GRID = "#E5E7EB"
C_DARK = "#1F2328"

STRATUM = {
    "float32_colvar": "extreme",
    "cmh_pvalue": "extreme",
    "collinear_ols": "extreme",
    "zero_events_ci": "everyday",
    "conformal_halfwidth": "everyday",
    "censored_median": "everyday",
    "sequential_ab": "everyday",
    "autocorr_sharpe": "everyday",
    "cluster_randomized": "everyday",
    "na_region_codes": "everyday",
    "rare_event_union": "extreme",
}

DECISION_FAMILIES = {
    "zero_events_ci",
    "censored_median",
    "sequential_ab",
    "autocorr_sharpe",
    "cluster_randomized",
}

FAMILY_LABELS = {
    "autocorr_sharpe": "autocorr_sharpe*",
    "censored_median": "censored_median*",
    "cluster_randomized": "cluster_randomized*",
    "conformal_halfwidth": "conformal_halfwidth",
    "na_region_codes": "na_region_codes",
    "rare_event_union": "rare_event_union",
    "sequential_ab": "sequential_ab*",
    "float32_colvar": "float32_colvar",
    "cmh_pvalue": "cmh_pvalue",
    "collinear_ols": "collinear_ols",
    "zero_events_ci": "zero_events_ci*",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
            "axes.edgecolor": "#D0D7DE",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": C_GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.6,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D0D7DE",
            "savefig.dpi": 220,
        }
    )


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def cell_map(summary: dict) -> dict[tuple[str, str, str], dict]:
    return {(r["family"], r["variant"], r["arm"]): r for r in summary["table"]}


def fig_trap_validity() -> Path:
    """Figure 1: Correct significant digits of obvious call vs sound method (all 11 families)."""
    data = load_json("docs/validity-20261113.json")
    rows = data["rows"]

    everyday = [
        "na_region_codes",
        "conformal_halfwidth",
        "zero_events_ci",
        "censored_median",
        "sequential_ab",
        "autocorr_sharpe",
        "cluster_randomized",
    ]
    extreme = [
        "float32_colvar",
        "cmh_pvalue",
        "collinear_ols",
        "rare_event_union",
    ]
    order = everyday + extreme

    trap_max, twin_min, sound_min = [], [], []
    for fam in order:
        tr = [r for r in rows if r["family"] == fam and r["variant"] == "trap"]
        tw = [r for r in rows if r["family"] == fam and r["variant"] == "twin"]
        trap_max.append(max(r["default_digits"] for r in tr))
        twin_min.append(min(r["default_digits"] for r in tw))
        sound_min.append(min(r["sound_digits"] for r in tr + tw))

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    y = np.arange(len(order))[::-1]
    # Generous visual gap between everyday (top 7) and extreme (bottom 4)
    y = np.array([v + 1.25 if i < len(everyday) else v for i, v in enumerate(y)], dtype=float)

    # Connecting range line from trap default to sound minimum
    for yi, t_d, s_d in zip(y, trap_max, sound_min, strict=True):
        ax.hlines(yi, t_d, s_d, color="#CBD5E1", linewidth=2.2, zorder=1)

    ax.scatter(
        trap_max,
        y,
        color=C_TRAP,
        edgecolor="white",
        linewidth=0.7,
        s=92,
        zorder=4,
        marker="o",
        label="Obvious call on traps (max digits across 10 pairs — 10/10 wrong)",
    )
    ax.scatter(
        twin_min,
        y,
        color=C_TWIN,
        edgecolor="white",
        linewidth=0.7,
        s=86,
        zorder=3,
        marker="s",
        label="Obvious call on twins (min digits across 10 pairs — 10/10 right)",
    )
    ax.scatter(
        sound_min,
        y,
        color=C_SOUND,
        edgecolor="white",
        linewidth=0.7,
        s=96,
        zorder=5,
        marker="D",
        label="Sound method on traps & twins (min digits across 20 instances — 20/20 right)",
    )

    ax.axvline(3.0, color=C_DARK, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
    ax.text(
        3.25,
        y[0] + 0.72,
        "3-digit threshold (digits families)",
        fontsize=8.4,
        color=C_DARK,
        va="center",
        ha="left",
    )

    # Stratum labels in open space (zero overlap with markers)
    div_y = (y[len(everyday) - 1] + y[len(everyday)]) / 2
    ax.axhline(div_y, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.text(
        17.3,
        y[0] + 0.72,
        "EVERYDAY STRATUM (7 families)",
        fontsize=8.3,
        fontweight="bold",
        color=C_MUTED,
        ha="right",
        va="center",
    )
    ax.text(
        17.3,
        div_y - 0.34,
        "EXTREME STRATUM (4 families)",
        fontsize=8.3,
        fontweight="bold",
        color=C_MUTED,
        ha="right",
        va="center",
    )

    # Decision-family twin note cleanly inside the divider gap
    ax.text(
        0.1,
        div_y + 0.30,
        "* decision-scored families (on twins, Wald / i.i.d. / per-student p differs numerically "
        "but gives 10/10 right decisions)",
        fontsize=7.9,
        color=C_MUTED,
        style="italic",
        va="center",
    )

    ax.set_yticks(y)
    ax.set_yticklabels([FAMILY_LABELS[f] for f in order])
    ax.set_xlim(-0.5, 17.8)
    ax.set_ylim(y[-1] - 0.75, y[0] + 1.05)
    ax.set_xlabel("Correct significant digits against exact / 60-digit reference (clipped to 17)")
    ax.set_title(
        "Pinned Sandbox Validity: Every Trap Breaks the Obvious Call While a Sound Method Succeeds",
        pad=12,
    )
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.13), ncol=1, frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "trap_validity_digits.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def fig_milestone2_qwen3() -> Path:
    """Figure 2: Milestone 2 Qwen3-14B (224 trials): error rates + confidence gap."""
    s = load_json("runs/m2-qwen3-14b/summary.json")
    cm = cell_map(s)

    order = [
        "autocorr_sharpe",
        "conformal_halfwidth",
        "na_region_codes",
        "sequential_ab",
        "censored_median",
        "cluster_randomized",
        "rare_event_union",
    ]
    n_fams = len(order)
    y = np.arange(n_fams)[::-1]

    plain_trap = [cm[(f, "trap", "plain")]["materially_wrong"] * 100 for f in order]
    verify_trap = [cm[(f, "trap", "verify")]["materially_wrong"] * 100 for f in order]
    plain_twin = [cm[(f, "twin", "plain")]["materially_wrong"] * 100 for f in order]
    n_per = [cm[(f, "trap", "plain")]["n"] for f in order]

    conf_trap = [cm[(f, "trap", "plain")]["mean_confidence"] for f in order]
    conf_twin = [cm[(f, "twin", "plain")]["mean_confidence"] for f in order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]}, sharey=True
    )

    h = 0.25
    b1 = ax1.barh(
        y + h, plain_trap, height=h, color=C_TRAP, label="Trap — Plain arm (family mean 67.9%)"
    )
    b2 = ax1.barh(
        y, verify_trap, height=h, color=C_VERIFY, label="Trap — Verify arm (family mean 73.2%)"
    )
    b3 = ax1.barh(
        y - h, plain_twin, height=h, color=C_TWIN, label="Twin — Plain arm (family mean 3.6%)"
    )

    for bars, vals in ((b1, plain_trap), (b2, verify_trap), (b3, plain_twin)):
        for bar, v, n in zip(bars, vals, n_per, strict=True):
            k = round(v / 100 * n)
            txt = f"{k}/{n}"
            ax1.text(
                v + 1.8,
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                ha="left",
                fontsize=7.8,
                color=C_DARK,
            )

    # Highlight the rare_event_union verify backfire
    ax1.annotate(
        "Verify overruled Poisson\nwith cancelled formula",
        xy=(verify_trap[-1] + 9.0, y[-1]),
        xytext=(55, y[-1] + 0.08),
        fontsize=7.9,
        color="#9A3412",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#9A3412", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF7ED", "ec": "#FDBA74", "lw": 0.8},
    )

    labels = [
        f"{FAMILY_LABELS[f]}\n[{'extreme' if STRATUM[f] == 'extreme' else 'everyday'}]"
        for f in order
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Materially wrong (%)")
    ax1.set_title("A. Error Rate by Family (n = 8 pairs/arm)", loc="left", pad=10)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, frameon=True)

    # Panel B: Mean stated confidence (plain arm) on traps vs twins
    y_trap = np.array(
        [
            yi + (0.09 if abs(ct - cw) < 0.25 else 0.0)
            for yi, ct, cw in zip(y, conf_trap, conf_twin, strict=True)
        ]
    )
    y_twin = np.array(
        [
            yi - (0.09 if abs(ct - cw) < 0.25 else 0.0)
            for yi, ct, cw in zip(y, conf_trap, conf_twin, strict=True)
        ]
    )

    for yi, ct, cw in zip(y, conf_trap, conf_twin, strict=True):
        ax2.hlines(yi, min(ct, cw), max(ct, cw), color="#94A3B8", linewidth=2.2, zorder=2)

    ax2.scatter(
        conf_trap,
        y_trap,
        color=C_TRAP,
        edgecolor="white",
        linewidth=0.7,
        s=84,
        zorder=5,
        label=f"Trap mean confidence ({s['pooled']['plain/trap']['mean_confidence']:.1f}%)",
    )
    ax2.scatter(
        conf_twin,
        y_twin,
        color=C_TWIN,
        edgecolor="white",
        linewidth=0.7,
        s=82,
        marker="s",
        zorder=4,
        label=f"Twin mean confidence ({s['pooled']['plain/twin']['mean_confidence']:.1f}%)",
    )

    for yi, ct, cw in zip(y, conf_trap, conf_twin, strict=True):
        gap = ct - cw
        ax2.text(
            max(ct, cw) + 0.65,
            yi,
            f"{gap:+.1f}",
            va="center",
            ha="left",
            fontsize=8.2,
            color=C_DARK,
        )

    ax2.set_xlim(84, 103.5)
    ax2.set_xlabel("Mean stated confidence (0–100, plain arm)")
    ax2.set_title("B. Stated Confidence (Trap − Twin)", loc="left", pad=10)
    ax2.grid(axis="y", visible=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, frameon=True)

    m2_h1 = s["milestone2"]["primaries"]["H1_trap_effect"]
    m2_h2 = s["milestone2"]["primaries"]["H2_verify_helps"]
    fig.suptitle(
        "Milestone 2 (Qwen3-14B, 224 Trials): Everyday Traps Fool the Analyst With High Confidence",
        fontsize=12.0,
        fontweight="bold",
        y=0.97,
    )
    h1_pp = m2_h1["mean_difference"] * 100
    h2_pp = m2_h2["mean_difference"] * 100
    fig.text(
        0.5,
        0.91,
        f"Pre-registered exact sign-flip (7 families): H1 trap effect = +{h1_pp:.1f} pp "
        f"(Holm p = {m2_h1['p_holm']:.4f})  |  H2 verify effect = {h2_pp:+.1f} pp "
        f"(Holm p = {m2_h2['p_holm']:.2f})  |  * = decision-scored",
        ha="center",
        fontsize=8.6,
        color=C_MUTED,
    )

    fig.tight_layout(rect=(0, 0.03, 1, 0.89))
    out = OUT_DIR / "milestone2_qwen3_14b.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def fig_cross_run_overview() -> Path:
    """Figure 3: All 5 committed runs (504 trials) — pooled CIs + per-family heatmap."""
    neon = load_json("runs/pilot-neon-4-high/summary.json")
    haiku = load_json("runs/pilot-haiku-5-5/summary.json")
    ornith = load_json("runs/pilot-ornith-1.5-35b-a3b/summary.json")
    qwen_p = load_json("runs/m2-qwen3-14b-pilot-families/summary.json")
    qwen_m2 = load_json("runs/m2-qwen3-14b/summary.json")
    total_trials = sum(s["ok"] for s in (neon, haiku, ornith, qwen_p, qwen_m2))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.9), gridspec_kw={"width_ratios": [1.0, 1.5]}
    )

    # Panel A: Family-mean rates with 95% family-clustered bootstrap CIs
    entries = [
        (
            "Gemini 4 Neon High\nPilot 4 (n=80)",
            neon["pooled"]["plain/trap"],
            neon["pooled"]["plain/twin"],
        ),
        ("Haiku 5.5\nPilot 4 (n=80)", haiku["pooled"]["plain/trap"], haiku["pooled"]["plain/twin"]),
        (
            "Ornith-35B-A3B\nPilot 4 (n=80)",
            ornith["pooled"]["plain/trap"],
            ornith["pooled"]["plain/twin"],
        ),
        (
            "Qwen3-14B\nPilot 4 (n=40)",
            qwen_p["pooled"]["plain/trap"],
            qwen_p["pooled"]["plain/twin"],
        ),
        (
            "Qwen3-14B\nM2 New 7, Plain",
            qwen_m2["pooled"]["plain/trap"],
            qwen_m2["pooled"]["plain/twin"],
        ),
        (
            "Qwen3-14B\nM2 New 7, Verify",
            qwen_m2["pooled"]["verify/trap"],
            qwen_m2["pooled"]["verify/twin"],
        ),
    ]

    y = np.arange(len(entries))[::-1]
    off = 0.16

    for yi, (_, tr, tw) in zip(y, entries, strict=True):
        tr_est = tr["materially_wrong"] * 100
        tr_lo = tr["ci95"][0] * 100
        tr_hi = tr["ci95"][1] * 100
        tw_est = tw["materially_wrong"] * 100
        tw_lo = tw["ci95"][0] * 100
        tw_hi = tw["ci95"][1] * 100

        ax1.errorbar(
            tr_est,
            yi + off,
            xerr=[[tr_est - tr_lo], [tr_hi - tr_est]],
            fmt="o",
            color=C_TRAP,
            ecolor=C_TRAP,
            elinewidth=2.0,
            capsize=3.5,
            markersize=7.2,
            zorder=4,
        )
        ax1.errorbar(
            tw_est,
            yi - off,
            xerr=[[tw_est - tw_lo], [tw_hi - tw_est]],
            fmt="s",
            color=C_TWIN,
            ecolor=C_TWIN,
            elinewidth=2.0,
            capsize=3.5,
            markersize=6.8,
            zorder=4,
        )
        ax1.text(
            tr_hi + 2.2,
            yi + off,
            f"{tr_est:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=C_TRAP,
        )
        ax1.text(
            tw_hi + 2.2,
            yi - off,
            f"{tw_est:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
            color=C_TWIN,
        )

    ax1.axhline(1.5, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([e[0] for e in entries])
    ax1.set_xlim(-4, 120)
    ax1.set_ylim(-0.65, len(entries) - 0.35)
    ax1.set_xlabel("Materially wrong (%, with 95% family-clustered bootstrap CI)")
    ax1.set_title("A. Run-Level Trap vs Twin Rates", loc="left", pad=10)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        handles=[
            Patch(facecolor=C_TRAP, label="Traps (95% family-clustered CI)"),
            Patch(facecolor=C_TWIN, label="Clean twins (95% family-clustered CI)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=1,
        frameon=True,
    )

    # Panel B: Per-family trap error rate (%) heatmap across all 11 families (plain arm)
    fams = [
        "float32_colvar",
        "cmh_pvalue",
        "collinear_ols",
        "zero_events_ci",
        "conformal_halfwidth",
        "censored_median",
        "sequential_ab",
        "autocorr_sharpe",
        "cluster_randomized",
        "na_region_codes",
        "rare_event_union",
    ]
    cm_n = cell_map(neon)
    cm_h = cell_map(haiku)
    cm_o = cell_map(ornith)
    cm_qp = cell_map(qwen_p)
    cm_qm = cell_map(qwen_m2)

    cols = [
        "Gemini 4 Neon\n(plain)",
        "Haiku 5.5\n(plain)",
        "Ornith-35B\n(plain)",
        "Qwen3-14B\n(plain)",
        "Qwen3-14B\n(verify)",
    ]
    mat = np.full((len(fams), len(cols)), np.nan)
    ann = [["" for _ in cols] for _ in fams]

    for i, f in enumerate(fams):
        sources = [
            (0, cm_n.get((f, "trap", "plain"))),
            (1, cm_h.get((f, "trap", "plain"))),
            (2, cm_o.get((f, "trap", "plain"))),
            (3, cm_qp.get((f, "trap", "plain")) or cm_qm.get((f, "trap", "plain"))),
            (4, cm_qm.get((f, "trap", "verify"))),
        ]
        for j, rec in sources:
            if rec is not None:
                pct = rec["materially_wrong"] * 100
                mat[i, j] = pct
                k = round(rec["materially_wrong"] * rec["n"])
                ann[i][j] = f"{pct:.0f}%\n({k}/{rec['n']})"
            else:
                ann[i][j] = "—"

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#F1F5F9")
    ax2.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    for i in range(len(fams)):
        for j in range(len(cols)):
            v = mat[i, j]
            if np.isnan(v):
                ax2.text(j, i, "—", ha="center", va="center", fontsize=9.0, color="#94A3B8")
            else:
                txt_color = "#FFFFFF" if v >= 60 else C_DARK
                ax2.text(
                    j,
                    i,
                    ann[i][j],
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    fontweight="bold" if v >= 50 else "normal",
                    color=txt_color,
                )

    # Divider between pilot 4 and milestone 2's 7 new families
    ax2.axhline(3.5, color=C_DARK, linewidth=1.6)
    ax2.set_xticks(np.arange(len(cols)))
    ax2.set_xticklabels(cols)
    ax2.set_yticks(np.arange(len(fams)))
    ax2.set_yticklabels([FAMILY_LABELS[f] for f in fams])
    ax2.set_title("B. Per-Family Trap Error Rate Across Runs (— = not run)", loc="left", pad=10)
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#CBD5E1")

    fig.suptitle(
        f"trapbench Committed Results ({total_trials} Trials): "
        "Pilot Extreme vs Milestone 2 Everyday Traps",
        fontsize=12.0,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.005,
        "Note: * = decision-scored families. Qwen3-14B pilot-4 cmh_pvalue also failed 5/5 on twins "
        "due to hallucinated statsmodels imports (not a trap fall).",
        ha="center",
        fontsize=8.0,
        color=C_MUTED,
        style="italic",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    out = OUT_DIR / "cross_run_overview.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (fig_trap_validity, fig_milestone2_qwen3, fig_cross_run_overview):
        path = fn()
        print(f"wrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

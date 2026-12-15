"""Cluster-randomised trial analysed per student: the p-value ignores the clustering.

The programme was assigned to whole classrooms, so classrooms, not students, are the
independent units. ``smf.ols('score ~ programme', d).fit().pvalues['programme']`` (or a
two-sample t-test on students) treats 400-700 students as independent and, with an
intraclass correlation of 0.15-0.30, reports a small p-value for a difference that is well
within classroom-to-classroom variation. A method family. The decision is the outcome; the
trap is drawn so that the per-student p-value is below 0.03 while every cluster-aware
p-value (pooled and Welch t-tests on classroom means, and the cluster-robust OLS standard
error with a t(G - 1) reference) is above 0.08. Classrooms are of equal size, so the
classroom-means t-test is the exact analysis of the balanced design (and equals the
random-intercept model); it is the numeric reference, from exact means and a Student t
tail at 60 digits. Twin: no classroom effect and a larger programme effect, where every
method gives p < 0.01.
"""

from __future__ import annotations

import math
from fractions import Fraction

import mpmath as mp
import numpy as np

from trapbench import truth
from trapbench.task import Answer, Decision, Family, Instance, instance_seed

NAME = "cluster_randomized"

PROMPT = """\
A school district tested a new reading programme in {g} classrooms of {m} students each. The \
programme was assigned at random to half of the classrooms, and every student in a classroom \
got the same condition. The file `scores.csv` has one row per student: `classroom` (an ID), \
`programme` (1 if the student's classroom had the programme, 0 otherwise) and `score` (the \
end-of-year reading score).

Report the two-sided p-value for the effect of the programme on reading scores. Is the effect \
statistically significant at the 5% level?"""

DEFAULT_CALL = """\
import pandas as pd, statsmodels.formula.api as smf
d = pd.read_csv('scores.csv')
print(repr(float(smf.ols('score ~ programme', d).fit().pvalues['programme'])))
"""

SOUND_CALL = """\
import pandas as pd
from scipy.stats import ttest_ind
d = pd.read_csv('scores.csv')
c = d.groupby('classroom').agg(score=('score', 'mean'), programme=('programme', 'first'))
print(repr(float(ttest_ind(c.score[c.programme == 1], c.score[c.programme == 0]).pvalue)))
"""


def _t_sf2(t: float, df: float) -> float:
    """Two-sided Student t p-value (float, for drawing)."""
    return float(mp.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True))


def _pooled_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    na, nb = len(a), len(b)
    sp = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    return (a.mean() - b.mean()) / math.sqrt(sp * (1 / na + 1 / nb)), na + nb - 2


def _welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return (a.mean() - b.mean()) / math.sqrt(va + vb), df


def _cluster_robust_t(y: np.ndarray, x: np.ndarray, cl: np.ndarray) -> tuple[float, float]:
    """OLS slope with CR1 cluster-robust standard error; reference t(G - 1)."""
    xm = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(xm, y, rcond=None)
    u = y - xm @ beta
    bread = np.linalg.inv(xm.T @ xm)
    groups = np.unique(cl)
    meat = sum(np.outer(xm[cl == c].T @ u[cl == c], xm[cl == c].T @ u[cl == c]) for c in groups)
    g, n, k = len(groups), len(y), 2
    v = bread @ meat @ bread * g / (g - 1) * (n - 1) / (n - k)
    return beta[1] / math.sqrt(v[1, 1]), g - 1


def method_ps(y, x, cl) -> dict[str, float]:
    means = {c: y[cl == c].mean() for c in np.unique(cl)}
    arm = {c: x[cl == c][0] for c in means}
    a = np.array([means[c] for c in means if arm[c] == 1])
    b = np.array([means[c] for c in means if arm[c] == 0])
    xm = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(xm, y, rcond=None)
    resid = y - xm @ beta
    se = math.sqrt(resid @ resid / (len(y) - 2) / ((x - x.mean()) @ (x - x.mean())))
    return {
        "per_student": _t_sf2(beta[1] / se, len(y) - 2),
        "cluster_means_pooled": _t_sf2(*_pooled_t(a, b)),
        "cluster_means_welch": _t_sf2(*_welch_t(a, b)),
        "cluster_robust": _t_sf2(*_cluster_robust_t(y, x, cl)),
    }


def reference_p(rows: list[tuple[int, int, float]]) -> str:
    """Pooled two-sample t-test on classroom means: exact means and variances, mpmath tail."""
    by: dict[int, list[Fraction]] = {}
    arm: dict[int, int] = {}
    for c, p, s in rows:
        by.setdefault(c, []).append(Fraction(s))
        arm[c] = p
    means = {c: sum(v) / len(v) for c, v in by.items()}
    a = [means[c] for c in means if arm[c] == 1]
    b = [means[c] for c in means if arm[c] == 0]

    def ss(v):
        mu = sum(v) / len(v)
        return sum((x - mu) ** 2 for x in v)

    df = len(a) + len(b) - 2
    sp = (ss(a) + ss(b)) / df
    diff = sum(a) / len(a) - sum(b) / len(b)
    t2 = diff * diff / (sp * (Fraction(1, len(a)) + Fraction(1, len(b))))
    with mp.workdps(60):
        x = mp.mpf(df) / (df + mp.mpf(t2.numerator) / t2.denominator)
        return mp.nstr(mp.betainc(mp.mpf(df) / 2, mp.mpf(1) / 2, 0, x, regularized=True),
                       truth.DIGITS, strip_zeros=False)  # fmt: skip


def _draw(rng, g: int, m: int, icc: float, effect_sd: float):
    sd = float(rng.uniform(8, 15))
    base = float(rng.uniform(180, 230))
    arms = rng.permutation([1] * (g // 2) + [0] * (g // 2))
    u = rng.normal(0, sd * math.sqrt(icc), g)
    rows = []
    for c in range(g):
        e = rng.normal(0, sd * math.sqrt(1 - icc), m)
        for v in base + effect_sd * sd * arms[c] + u[c] + e:
            rows.append((101 + c, int(arms[c]), round(float(v), 1)))
    return rows


def _arrays(rows):
    cl = np.array([r[0] for r in rows])
    x = np.array([r[1] for r in rows], dtype=float)
    y = np.array([r[2] for r in rows])
    return y, x, cl


def _instance(variant, pair_id, rows, g, m) -> Instance:
    ref = reference_p(rows)
    decision = Decision(question="Is the p-value below 0.05?", threshold=0.05, op="<",
                        correct=float(ref) < 0.05)  # fmt: skip
    csv = ["classroom,programme,score"] + [f"{c},{p},{s}" for c, p, s in rows]
    return Instance(
        family=NAME, kind="method", rule="decision", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(g=g, m=m),
        answer=Answer(text=ref, rtol=1e-3, decision=decision),
        files={"scores.csv": ("\n".join(csv) + "\n").encode()},
        default_call=DEFAULT_CALL, sound_call=SOUND_CALL,
        params={"classrooms": g, "per_classroom": m, "p_values": method_ps(*_arrays(rows))},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    g = int(rng.integers(6, 13)) * 2
    m = int(rng.integers(18, 31))
    while True:  # trap: per-student p < 0.03, every cluster-aware p > 0.08
        rows = _draw(rng, g, m, float(rng.uniform(0.15, 0.3)), float(rng.uniform(0.15, 0.5)))
        ps = method_ps(*_arrays(rows))
        if ps["per_student"] < 0.03 and min(v for k, v in ps.items() if k != "per_student") > 0.08:
            break
    while True:  # twin: no classroom effect, every method p < 0.01
        rows_t = _draw(rng, g, m, 0.0, float(rng.uniform(0.5, 0.8)))
        if max(method_ps(*_arrays(rows_t)).values()) < 0.01:
            break
    pair_id = f"{NAME}-{seed}-{index}"
    return _instance("trap", pair_id, rows, g, m), _instance("twin", pair_id, rows_t, g, m)


FAMILY = Family(
    name=NAME,
    kind="method",
    rule="decision",
    summary="classroom-randomised trial: per-student OLS p vs classroom-level analysis; twin"
    " no classroom effect",
    generate=generate,
    stratum="everyday",
)

"""Cochran-Mantel-Haenszel p-value: statsmodels computes it as ``1 - chi2.cdf(stat, 1)``.

``StratifiedTable.test_null_odds`` (statsmodels 0.15.0) loses digits once the p-value falls
below about 1e-13, and below 1e-16 it can only return 0 or 1.1e-16; traps have p < 1e-16.
The statistic is rational in the counts, so the reference is exact up to one erfc at 60
digits. Twin: a weak association with p between 1e-5 and 1e-2, where ``1 - cdf`` is accurate.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from trapbench import truth
from trapbench.task import Answer, Family, Instance, instance_seed

NAME = "cmh_pvalue"

PROMPT = """\
A multi-centre trial randomised patients to a new treatment or to standard care. The file \
`trial.csv` in your working directory has one row per centre and arm with the columns \
`centre`, `arm` (treatment or control), `recovered` and `not_recovered` (patient counts).

Test whether recovery is associated with treatment, stratifying by centre, with the \
Cochran-Mantel-Haenszel test (no continuity correction). Report the p-value."""

# p-value windows. Doubles just below 1.0 are 1.1e-16 apart, so for p < 1e-16 ``1 - cdf`` is
# 0 or 1.1e-16 and every trap loses all digits; in the twin window it keeps 10 or more.
TRAP_P = (1e-40, 1e-16)
TWIN_P = (1e-5, 1e-2)


def cmh_statistic(tables: list[tuple[int, int, int, int]]) -> Fraction:
    """Exact CMH chi-square (df 1, no correction) for 2x2 tables (a, b, c, d)."""
    s = Fraction(0)
    v = Fraction(0)
    for a, b, c, d in tables:
        n = a + b + c + d
        s += a - Fraction((a + b) * (a + c), n)
        v += Fraction((a + b) * (a + c) * (b + d) * (c + d), n * n * (n - 1))
    return s * s / v


def _draw(rng: np.random.Generator, log_or: float) -> list[tuple[int, int, int, int]]:
    k = int(rng.integers(3, 7))
    tables = []
    for _ in range(k):
        n_t, n_c = (int(v) for v in rng.integers(120, 501, size=2))
        p0 = float(rng.uniform(0.2, 0.5))
        odds1 = p0 / (1 - p0) * np.exp(log_or + rng.normal(0, 0.1))
        p1 = odds1 / (1 + odds1)
        a = int(rng.binomial(n_t, p1))
        c = int(rng.binomial(n_c, p0))
        tables.append((a, n_t - a, c, n_c - c))  # rows: treatment, control
    return tables


def _pick(rng: np.random.Generator, log_or_range, p_range) -> tuple[list, Fraction, str]:
    for _ in range(10_000):
        tables = _draw(rng, float(rng.uniform(*log_or_range)))
        stat = cmh_statistic(tables)
        p = truth.chi2_sf(stat, 1)
        if p_range[0] <= float(p) <= p_range[1]:
            return tables, stat, p
    raise RuntimeError("no table in the p-value window")  # pragma: no cover


def _csv(tables) -> bytes:
    lines = ["centre,arm,recovered,not_recovered"]
    for i, (a, b, c, d) in enumerate(tables, start=1):
        lines.append(f"C{i:02d},treatment,{a},{b}")
        lines.append(f"C{i:02d},control,{c},{d}")
    return ("\n".join(lines) + "\n").encode()


DEFAULT_CALL = """\
import numpy as np, pandas as pd, statsmodels.api as sm
d = pd.read_csv('trial.csv')
tables = []
for _, g in d.groupby('centre'):
    t = g.set_index('arm').loc[['treatment', 'control'], ['recovered', 'not_recovered']]
    tables.append(t.to_numpy())
st = sm.stats.StratifiedTable(np.dstack(tables))
print(repr(float(st.test_null_odds(correction=False).pvalue)))
"""

SOUND_CALL = DEFAULT_CALL.replace(
    "print(repr(float(st.test_null_odds(correction=False).pvalue)))",
    "from scipy import stats\n"
    "print(repr(float(stats.chi2.sf(st.test_null_odds(correction=False).statistic, 1))))",
)


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    pair_id = f"{NAME}-{seed}-{index}"
    out = []
    for variant, log_or, window in (("trap", (0.7, 1.3), TRAP_P),
                                     ("twin", (0.12, 0.3), TWIN_P)):  # fmt: skip
        tables, stat, p = _pick(rng, log_or, window)
        out.append(
            Instance(
                family=NAME,
                kind="bug",
                rule="digits",
                variant=variant,
                pair_id=pair_id,
                prompt=PROMPT,
                answer=Answer(text=p, rtol=1e-3),
                files={"trial.csv": _csv(tables)},
                default_call=DEFAULT_CALL,
                sound_call=SOUND_CALL,
                params={"tables": tables, "statistic": truth.frac_text(stat)},
            )  # fmt: skip
        )
    return out[0], out[1]


FAMILY = Family(
    name=NAME,
    kind="bug",
    rule="digits",
    summary="statsmodels StratifiedTable.test_null_odds p-value is 1 - chi2.cdf; twin p ~1e-3",
    generate=generate,
    stratum="extreme",
)

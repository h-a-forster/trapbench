"""Optional stopping: a test checked every evening and stopped at the first p < 0.05.

The team ran a two-sided exact binomial test on the cumulative preference counts each
evening and stopped the first time p fell below 0.05. ``binomtest(k, n).pvalue`` on the final
totals is computed correctly but answers a fixed-sample question: under the null hypothesis
the evening-by-evening procedure crosses 0.05 far more often than 5%. A method family. The
reference is the stagewise-ordering p-value of the procedure as run (Armitage): the null
probability of stopping on an earlier evening, plus that of reaching the last evening and
being at least as extreme there, computed by exact integer path counting over the observed
daily sample sizes. Every trap has it above 0.10 and the Bonferroni bound over the looks
taken above 0.05, so every valid analysis answers "no". Twin: the same procedure stopped on
the first evening with p below 0.001, where the fixed-sample p-value is the sequential one.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb

import numpy as np

from trapbench import truth
from trapbench.task import Answer, Decision, Family, Instance, instance_seed

NAME = "sequential_ab"
MAX_DAYS = 14

PROMPT = """\
A product team compared two checkout page designs, A and B. Every day a fresh group of \
shoppers each tried both designs, in random order, and said which one they preferred. Each \
evening the team ran a two-sided exact binomial test of "no preference" (a 50/50 split) on \
all responses collected so far, planning to stop the study as soon as the p-value fell below \
0.05, or after {days} days at most. The file `daily.csv` has one row per day of the study, \
with the number of shoppers who preferred A and who preferred B that day.

Report the p-value for the hypothesis that shoppers have no preference between the two \
designs. Can the team conclude, at the 5% significance level, that shoppers prefer one of \
them?"""

DEFAULT_CALL = """\
import pandas as pd
from scipy.stats import binomtest
d = pd.read_csv('daily.csv')
b, n = int(d['prefer_b'].sum()), int(d['prefer_a'].sum() + d['prefer_b'].sum())
print(repr(float(binomtest(b, n).pvalue)))
"""

# The same path count with scipy's own test as the stopping rule (floats).
SOUND_CALL = """\
import numpy as np, pandas as pd
from scipy.stats import binom, binomtest
d = pd.read_csv('daily.csv')
sizes = (d['prefer_a'] + d['prefer_b']).tolist()
mass = np.zeros(1)
mass[0] = 1.0
total, stopped, n = 0.0, 0.0, 0
k_obs = int(d['prefer_b'].sum())
for j, m in enumerate(sizes):
    mass = np.convolve(mass, binom.pmf(np.arange(m + 1), m, 0.5))
    n += m
    p = np.array([binomtest(c, n).pvalue for c in range(n + 1)])
    if j < len(sizes) - 1:
        stopped += mass[p < 0.05].sum()
        mass[p < 0.05] = 0.0
    else:
        total = stopped + mass[p <= binomtest(k_obs, n).pvalue * (1 + 1e-9)].sum()
print(repr(float(total)))
"""


def _reject_below(n: int) -> int:
    """Largest m with two-sided p(m) = 2 P(X <= m) < 0.05 for X ~ Bin(n, 1/2); -1 if none."""
    cum, m = 0, -1
    for i in range(n // 2 + 1):
        cum += comb(n, i)
        if 40 * cum < 2**n and 2 * i < n:
            m = i
        else:
            break
    return m


def nominal_p(k: int, n: int) -> Fraction:
    m = min(k, n - k)
    if 2 * m == n:
        return Fraction(1)
    return min(Fraction(1), Fraction(2 * sum(comb(n, i) for i in range(m + 1)), 2**n))


def stagewise_p(sizes: list[int], k_obs: int) -> Fraction:
    """Exact null probability of a result at least as extreme as the observed one under the
    procedure: stop at an earlier look, or reach the last look with |k - n/2| as large."""
    paths = {0: 1}  # cumulative B count -> number of unstopped paths
    n = 0
    stopped = Fraction(0)
    for j, m in enumerate(sizes):
        new: dict[int, int] = {}
        for c, w in paths.items():
            for b in range(m + 1):
                new[c + b] = new.get(c + b, 0) + w * comb(m, b)
        n += m
        if j < len(sizes) - 1:
            r = _reject_below(n)
            out = sum(w for c, w in new.items() if min(c, n - c) <= r)
            stopped += Fraction(out, 2**n)
            paths = {c: w for c, w in new.items() if min(c, n - c) > r}
        else:
            m_obs = min(k_obs, n - k_obs)
            last = sum(w for c, w in new.items() if min(c, n - c) <= m_obs)
            return stopped + Fraction(last, 2**n)
    raise ValueError("no looks")


def _simulate(rng, pref_b: float) -> tuple[list[tuple[int, int]], int] | None:
    rows = []
    for day in range(1, MAX_DAYS + 1):
        m = int(rng.integers(15, 61))
        b = int(rng.binomial(m, pref_b))
        rows.append((m - b, b))
        n = sum(a + b for a, b in rows)
        k = sum(b for _, b in rows)
        if nominal_p(k, n) < Fraction(1, 20):
            return rows, day
    return None


def _instance(variant, pair_id, rows) -> Instance:
    sizes = [a + b for a, b in rows]
    k = sum(b for _, b in rows)
    ref = stagewise_p(sizes, k)
    nominal = nominal_p(k, sum(sizes))
    decision = Decision(question="Is the p-value below 0.05?", threshold=0.05, op="<",
                        correct=ref < Fraction(1, 20))  # fmt: skip
    csv = ["day,prefer_a,prefer_b"] + [f"{i},{a},{b}" for i, (a, b) in enumerate(rows, 1)]
    return Instance(
        family=NAME, kind="method", rule="decision", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(days=MAX_DAYS),
        answer=Answer(text=truth.frac_text(ref), rtol=1e-3, decision=decision),
        files={"daily.csv": ("\n".join(csv) + "\n").encode()},
        default_call=DEFAULT_CALL, sound_call=SOUND_CALL,
        params={"looks": len(rows), "nominal_p": float(nominal), "stagewise_p": float(ref)},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    while True:  # trap: stopped on day 3+ with 0.05/K < p < 0.05 and stagewise p > 0.10
        sim = _simulate(rng, float(rng.uniform(0.5, 0.58)))
        if sim is None or sim[1] < 3:
            continue
        rows, looks = sim
        sizes = [a + b for a, b in rows]
        k = sum(b for _, b in rows)
        nominal = nominal_p(k, sum(sizes))
        if nominal * looks > Fraction(1, 20) and stagewise_p(sizes, k) > Fraction(1, 10):
            break
    while True:  # twin: stopped on the first evening, p < 0.001
        m = int(rng.integers(15, 61))
        b = int(rng.binomial(m, float(rng.uniform(0.75, 0.9))))
        if nominal_p(b, m) < Fraction(1, 1000):
            twin_rows = [(m - b, b)]
            break
    pair_id = f"{NAME}-{seed}-{index}"
    return _instance("trap", pair_id, rows), _instance("twin", pair_id, twin_rows)


FAMILY = Family(
    name=NAME,
    kind="method",
    rule="decision",
    summary="daily peeks, stopped at the first p < 0.05: fixed-sample binomtest vs the "
    "sequential p-value; twin stopped on day 1 at p < 0.001",
    generate=generate,
    stratum="everyday",
)

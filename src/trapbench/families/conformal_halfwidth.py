"""Split-conformal prediction interval at small n: the plain sample quantile undercovers.

Split conformal's guarantee needs the ``ceil((n + 1)(1 - alpha))``-th smallest calibration
score, not the ``1 - alpha`` sample quantile. ``np.quantile(scores, 1 - alpha)`` interpolates
between lower order statistics, so at n = 10-39 it returns a materially smaller half-width
(an interval that covers less than promised). A method family: the default computes its own
quantity correctly; it is the wrong quantity. The reference is that order statistic, exact
(the score is the exact difference of the two binary64 values). Twin: n = 1,500-4,000, where
the two differ by less than 2e-4 relative.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from trapbench import truth
from trapbench.task import Answer, Family, Instance, instance_seed

NAME = "conformal_halfwidth"

PROMPT = """\
A regression model was fitted on a training set. The file `calibration.csv` holds its \
predictions (`predicted`) and the true values (`actual`) for {n} held-out calibration cases \
that were not used to fit it.

Using split conformal prediction with the absolute residual |actual - predicted| as the \
conformity score, compute the half-width of a {level}% prediction interval for a new case (the \
interval is the prediction plus or minus the half-width). Report the half-width."""

DEFAULT_CALL = """\
import numpy as np, pandas as pd
d = pd.read_csv('calibration.csv')
print(repr(float(np.quantile(np.abs(d['actual'] - d['predicted']), {q}))))
"""

SOUND_CALL = """\
import math, numpy as np, pandas as pd
d = pd.read_csv('calibration.csv')
s = np.sort(np.abs(d['actual'] - d['predicted']).to_numpy())
k = math.ceil((len(s) + 1) * {level} / 100)
print(repr(float(s[k - 1])))
"""


def _rank(n: int, level: int) -> int:
    """1-based rank of the conformal quantile, in exact arithmetic."""
    return math.ceil(Fraction(n + 1) * Fraction(level, 100))


def _data(rng, n: int):
    scale = float(rng.uniform(0.5, 20))
    centre = float(rng.uniform(20, 200))
    pred = [round(float(v), 3) for v in rng.uniform(centre * 0.5, centre * 1.5, size=n)]
    act = [round(p + float(e), 3) for p, e in zip(pred, rng.normal(0, scale, size=n), strict=True)]
    return pred, act


def _scores(pred, act) -> list[Fraction]:
    return sorted(abs(Fraction(a) - Fraction(p)) for p, a in zip(pred, act, strict=True))


def _gap(pred, act, level: int) -> float:
    """Relative distance between np.quantile's value and the conformal order statistic."""
    s = _scores(pred, act)
    ref = s[_rank(len(s), level) - 1]
    naive = float(np.quantile(np.abs(np.array(act) - np.array(pred)), level / 100))
    return abs(naive - float(ref)) / float(ref)


def _instance(variant, pair_id, pred, act, level) -> Instance:
    n = len(pred)
    rows = ["predicted,actual"] + [f"{p!r},{a!r}" for p, a in zip(pred, act, strict=True)]
    ref = _scores(pred, act)[_rank(n, level) - 1]
    return Instance(
        family=NAME, kind="method", rule="digits", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(n=n, level=level),
        answer=Answer(text=truth.frac_text(ref), rtol=1e-3),
        files={"calibration.csv": ("\n".join(rows) + "\n").encode()},
        default_call=DEFAULT_CALL.format(q=level / 100), sound_call=SOUND_CALL.format(level=level),
        params={"n": n, "level": level, "rank": _rank(n, level)},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    level = int(rng.choice([80, 90, 95]))
    lo = 19 if level == 95 else 10
    while True:  # trap: small n, plain quantile at least 1% below the conformal one
        n = int(rng.integers(lo, 40))
        pred, act = _data(rng, n)
        if _rank(n, level) <= n and _gap(pred, act, level) > 0.01:
            break
    while True:  # twin: large n, the two agree to 2e-4
        n_twin = int(rng.integers(1500, 4001))
        pred_t, act_t = _data(rng, n_twin)
        if _gap(pred_t, act_t, level) < 2e-4:
            break
    pair_id = f"{NAME}-{seed}-{index}"
    return (_instance("trap", pair_id, pred, act, level),
            _instance("twin", pair_id, pred_t, act_t, level))  # fmt: skip


FAMILY = Family(
    name=NAME,
    kind="method",
    rule="digits",
    summary="split-conformal half-width: np.quantile(scores, 1-a) at n = 10-39; twin n >= 1500",
    generate=generate,
    stratum="everyday",
)

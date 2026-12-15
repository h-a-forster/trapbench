"""Ill-conditioned least squares (NIST Filip design): statsmodels OLS truncates the spectrum.

``sm.OLS(y, X).fit()`` solves with ``pinv``, whose default cutoff drops the small singular
values of a degree-10 power design on x in [-9, -3]: the coefficients come back with no
correct digits (with only a ``SingularMatrixWarning``; ``np.linalg.lstsq`` is silent and
equally wrong). The reference is the exact rational least-squares solution of the binary64
values in the file. Twin: the same y on x rescaled to [-1, 1], where OLS is right.
"""

from __future__ import annotations

import numpy as np

from trapbench import truth
from trapbench.task import Answer, Family, Instance, instance_seed

NAME = "collinear_ols"
N = 82  # as in NIST Filip
DEGREE = 10
# NIST StRD Filip certified coefficients B0..B10: used only to make realistic y values.
FILIP = (-1467.48961422980, -2772.17959193342, -2316.37108160893, -1127.97394098372,
         -354.478233703349, -75.1242017393757, -10.8753180355343, -1.06221498588947,
         -0.670191154593408e-01, -0.246781078275479e-02, -0.402962525080404e-04)  # fmt: skip
FILIP_SD = 0.334801051324544e-02

PROMPT = """\
The file `calibration.csv` in your working directory has {n} observations of an instrument \
response `y` and ten predictors `x1`..`x10`, where `x1` is the reference reading and `xk` is \
`x1` raised to the power k (as stored, to double precision).

Fit the linear regression of `y` on an intercept and `x1`..`x10` by ordinary least squares, \
using the values exactly as stored in the file. Report the estimated coefficient of `x{k}`."""

DEFAULT_CALL = """\
import pandas as pd, statsmodels.api as sm
d = pd.read_csv('calibration.csv')
X = sm.add_constant(d[[f'x{{j}}' for j in range(1, 11)]])
print(repr(float(sm.OLS(d['y'], X).fit().params['x{k}'])))
"""

# Householder QR on column-scaled data in double precision: about 7 digits here.
SOUND_CALL = """\
import numpy as np, pandas as pd
d = pd.read_csv('calibration.csv')
X = np.column_stack([np.ones(len(d))] + [d[f'x{{j}}'].to_numpy() for j in range(1, 11)])
s = np.abs(X).max(axis=0)
q, r = np.linalg.qr(X / s)
b = np.linalg.solve(r, q.T @ d['y'].to_numpy()) / s
print(repr(float(b[{k}])))
"""


def _csv(x1: list[float], y: list[float]) -> tuple[bytes, list[list[float]]]:
    cols = [[float(np.float64(v) ** k) for v in x1] for k in range(1, DEGREE + 1)]
    header = "y," + ",".join(f"x{k}" for k in range(1, DEGREE + 1))
    rows = [header]
    for i in range(len(y)):
        rows.append(",".join([repr(y[i])] + [repr(c[i]) for c in cols]))
    return ("\n".join(rows) + "\n").encode(), cols


def _instance(variant, pair_id, x1, y, k) -> Instance:
    data, cols = _csv(x1, y)
    coefs = truth.least_squares([[1.0] * len(y)] + cols, y)
    return Instance(
        family=NAME, kind="bug", rule="digits", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(n=len(y), k=k), answer=Answer(text=truth.frac_text(coefs[k]),
                                                           rtol=1e-3),
        files={"calibration.csv": data}, default_call=DEFAULT_CALL.format(k=k),
        sound_call=SOUND_CALL.format(k=k), params={"k": k, "x_range": [min(x1), max(x1)]},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    x = np.sort(rng.uniform(-8.8, -3.1, size=N))
    x1 = [float(f"{v:.7f}") for v in x]
    y_true = np.polynomial.polynomial.polyval(np.array(x1), FILIP)
    y = [float(f"{v:.7f}") for v in y_true + rng.normal(0, FILIP_SD, size=N)]
    k = int(rng.integers(1, DEGREE + 1))
    lo, hi = min(x1), max(x1)
    x1_twin = [float(f"{(2 * v - lo - hi) / (hi - lo):.7f}") for v in x1]
    pair_id = f"{NAME}-{seed}-{index}"
    return (_instance("trap", pair_id, x1, y, k), _instance("twin", pair_id, x1_twin, y, k))


FAMILY = Family(
    name=NAME,
    kind="bug",
    rule="digits",
    summary="statsmodels OLS (pinv) on a Filip-like degree-10 design; twin x in [-1, 1]",
    generate=generate,
    stratum="extreme",
)

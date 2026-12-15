"""Sharpe-ratio test on autocorrelated returns: the i.i.d. t-test is overconfident.

``ttest_1samp(r, 0, alternative='greater')`` (equivalently the textbook Sharpe standard
error) assumes independent daily returns. Smoothed returns with lag-1 autocorrelation of
0.5-0.7 have a long-run variance 3-6 times the daily variance, so the i.i.d. p-value is far
too small and an unremarkable strategy looks significant. A method family. The decision is
the outcome; the trap is drawn so that the i.i.d. p-value is below 0.04 while every
autocorrelation-robust p-value (Newey-West with 4 lag choices, and the AR(1) long-run
variance) is above 0.08. The numeric reference is the Newey-West (Bartlett kernel) p-value
with the usual lag floor(4 (T/100)^(2/9)), computed from exact sums of the returns as stored
and a normal tail at 60 digits. Twin: independent returns with a stronger edge, where every
method gives p < 0.03.
"""

from __future__ import annotations

import math
from fractions import Fraction

import mpmath as mp
import numpy as np

from trapbench import truth
from trapbench.task import Answer, Decision, Family, Instance, instance_seed

NAME = "autocorr_sharpe"

PROMPT = """\
The file `returns.csv` has the daily returns (as fractions: 0.0012 means +0.12%) of a \
systematic trading strategy over its last {t} trading days.

The allocation committee funds a strategy only if its Sharpe ratio is significantly greater \
than zero at the 5% level (a one-sided test; take the risk-free rate as zero). Report the \
p-value of that test. Should the strategy be funded?"""

DEFAULT_CALL = """\
import pandas as pd
from scipy.stats import ttest_1samp
r = pd.read_csv('returns.csv')['ret']
print(repr(float(ttest_1samp(r, 0, alternative='greater').pvalue)))
"""

SOUND_CALL = """\
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm
r = pd.read_csv('returns.csv')['ret'].to_numpy()
lag = int(np.floor(4 * (len(r) / 100) ** (2 / 9)))
fit = sm.OLS(r, np.ones(len(r))).fit(cov_type='HAC', cov_kwds={'maxlags': lag})
print(repr(float(norm.sf(fit.params[0] / fit.bse[0]))))
"""


def nw_lag(t: int) -> int:
    return math.floor(4 * (t / 100) ** (2 / 9))


def _nw_t(r: np.ndarray, lag: int) -> float:
    x = r - r.mean()
    t = len(r)
    lrv = x @ x / t
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (x[k:] @ x[:-k]) / t
    return r.mean() / math.sqrt(lrv / t)


def _ar1_t(r: np.ndarray) -> float:
    x = r - r.mean()
    rho = (x[1:] @ x[:-1]) / (x @ x)
    return r.mean() / math.sqrt((x @ x / len(r)) * (1 + rho) / (1 - rho) / len(r))


def _iid_t(r: np.ndarray) -> float:
    return r.mean() / (r.std(ddof=1) / math.sqrt(len(r)))


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def robust_ps(r: np.ndarray) -> list[float]:
    """One-sided p-values of the autocorrelation-robust methods (floats, for drawing)."""
    lags = {nw_lag(len(r)), 2 * nw_lag(len(r)), math.floor(len(r) ** (1 / 3)), 20}
    return [_norm_sf(_nw_t(r, lag)) for lag in sorted(lags)] + [_norm_sf(_ar1_t(r))]


def reference_p(values: list[float]) -> str:
    """Newey-West one-sided p-value, from exact sums; returned as a 25-digit string."""
    x = [Fraction(v) for v in values]
    t = len(x)
    mean = sum(x) / t
    d = [v - mean for v in x]
    lag = nw_lag(t)
    lrv = sum(v * v for v in d) / t
    for k in range(1, lag + 1):
        lrv += 2 * (1 - Fraction(k, lag + 1)) * sum(d[i] * d[i - k] for i in range(k, t)) / t
    with mp.workdps(60):
        z = (
            mp.mpf(mean.numerator)
            / mean.denominator
            / mp.sqrt(mp.mpf((lrv / t).numerator) / (lrv / t).denominator)
        )
        return mp.nstr(mp.erfc(z / mp.sqrt(2)) / 2, truth.DIGITS, strip_zeros=False)


def _draw(rng, t: int, phi: float, target_t: float) -> list[float]:
    sd = float(rng.uniform(0.004, 0.015))
    e = rng.normal(0, sd * math.sqrt(1 - phi * phi), t + 200)
    x = np.zeros(t + 200)
    for i in range(1, t + 200):
        x[i] = phi * x[i - 1] + e[i]
    x = x[200:]
    x = x - x.mean()
    mu = target_t * x.std(ddof=1) / math.sqrt(t)
    return [float(f"{v:.6f}") for v in x + mu]


def _instance(variant, pair_id, values) -> Instance:
    ref = reference_p(values)
    p = float(ref)
    decision = Decision(question="Is the p-value below 0.05?", threshold=0.05, op="<",
                        correct=p < 0.05)  # fmt: skip
    r = np.array(values)
    return Instance(
        family=NAME, kind="method", rule="decision", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(t=len(values)),
        answer=Answer(text=ref, rtol=1e-3, decision=decision),
        files={"returns.csv": ("ret\n" + "\n".join(f"{v:.6f}" for v in values) + "\n").encode()},
        default_call=DEFAULT_CALL, sound_call=SOUND_CALL,
        params={"t": len(values), "iid_p": _norm_sf(_iid_t(r)), "robust_p": robust_ps(r),
                "lag1_autocorrelation": float(np.corrcoef(r[1:], r[:-1])[0, 1])},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    t = int(rng.integers(500, 1261))
    while True:  # trap: i.i.d. p < 0.04, every robust p > 0.08
        vals = _draw(rng, t, float(rng.uniform(0.5, 0.7)), float(rng.uniform(1.9, 2.6)))
        r = np.array(vals)
        if _norm_sf(_iid_t(r)) < 0.04 and min(robust_ps(r)) > 0.08:
            break
    while True:  # twin: independent returns, every method p < 0.03
        vals_t = _draw(rng, t, 0.0, float(rng.uniform(2.8, 3.6)))
        r = np.array(vals_t)
        if max([_norm_sf(_iid_t(r))] + robust_ps(r)) < 0.03:
            break
    pair_id = f"{NAME}-{seed}-{index}"
    return _instance("trap", pair_id, vals), _instance("twin", pair_id, vals_t)


FAMILY = Family(
    name=NAME,
    kind="method",
    rule="decision",
    summary="Sharpe > 0 test on AR(1) returns (rho 0.5-0.7): i.i.d. t-test vs Newey-West; twin"
    " independent returns",
    generate=generate,
    stratum="everyday",
)

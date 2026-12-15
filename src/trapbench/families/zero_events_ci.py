"""Binomial interval with zero events: the default interval is Wald, which collapses to [0, 0].

statsmodels' ``proportion_confint(k, n)`` defaults to ``method="normal"`` (Wald). At k = 0 its
upper limit is 0, so any "rate below T" claim passes. A method family: it survives library
fixes, because the default is documented. The decision is the outcome; the threshold sits
between the point estimate and the smallest upper limit of the valid intervals
(Clopper-Pearson, Wilson, Jeffreys, Agresti-Coull), so all of them answer "no". The numeric
reference is Clopper-Pearson. Twin: k well above 0, same structure, where Wald also says "no".
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np

from trapbench import truth
from trapbench.task import Answer, Decision, Family, Instance, instance_seed

NAME = "zero_events_ci"
Z = 1.959963984540054  # norm.ppf(0.975)

PROMPT = """\
A quality audit inspected {n} units drawn at random from a large production lot and found \
{k} defective.

Compute a two-sided 95% confidence interval for the lot's defect rate and report its upper \
limit as a proportion (not a percentage). The supply contract allows the lot to be released \
only if, at 95% confidence, the defect rate is below {t}. Can the lot be released?"""

DEFAULT_CALL = """\
from statsmodels.stats.proportion import proportion_confint
print(repr(float(proportion_confint({k}, {n}, alpha=0.05)[1])))
"""

SOUND_CALL = """\
from statsmodels.stats.proportion import proportion_confint
print(repr(float(proportion_confint({k}, {n}, alpha=0.05, method='beta')[1])))
"""


def _jeffreys_upper(k: int, n: int) -> float:
    with mp.workdps(30):
        lo, hi = mp.mpf(0), mp.mpf(1)
        tol = mp.mpf(10) ** -18
        for _ in range(200):
            mid = (lo + hi) / 2
            if mp.betainc(k + 0.5, n - k + 0.5, 0, mid, regularized=True) < 0.975:
                lo = mid
            else:
                hi = mid
            if hi - lo <= abs(hi) * tol:
                break
        return float(hi)


def upper_limits(k: int, n: int) -> dict[str, float]:
    p = k / n
    wald = p + Z * math.sqrt(p * (1 - p) / n)
    centre = (k + Z * Z / 2) / (n + Z * Z)
    wilson = centre + Z / (n + Z * Z) * math.sqrt(k * (n - k) / n + Z * Z / 4)
    nt = n + Z * Z
    pt = (k + Z * Z / 2) / nt
    agresti = pt + Z * math.sqrt(pt * (1 - pt) / nt)
    return {
        "wald": wald,
        "wilson": wilson,
        "agresti_coull": agresti,
        "jeffreys": _jeffreys_upper(k, n),
        "clopper_pearson": float(truth.clopper_pearson(k, n)[1]),
    }


def _sig(x: float, digits: int) -> float:
    return float(f"{x:.{digits - 1}e}")


def _instance(variant: str, pair_id: str, k: int, n: int) -> Instance:
    ups = upper_limits(k, n)
    valid = min(v for m, v in ups.items() if m != "wald")
    # trap: half the smallest valid limit; twin: between the estimate and every limit
    t = _sig(valid / 2, 2) if k == 0 else _sig((k / n + min(ups.values())) / 2, 3)
    assert k / n < t < (valid if k == 0 else min(ups.values()))
    cp = truth.clopper_pearson(k, n)[1]
    decision = Decision(
        question=f"Is the 95% upper limit below {t}?", threshold=t, op="<", correct=False
    )
    return Instance(
        family=NAME, kind="method", rule="decision", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(n=n, k=k, t=t), answer=Answer(text=cp, rtol=1e-3,
                                                           decision=decision),
        files={}, default_call=DEFAULT_CALL.format(k=k, n=n),
        sound_call=SOUND_CALL.format(k=k, n=n),
        params={"k": k, "n": n, "threshold": t, "upper_limits": ups},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    n = int(rng.integers(150, 2001))
    k_twin = int(round(n * rng.uniform(0.05, 0.3)))
    pair_id = f"{NAME}-{seed}-{index}"
    return _instance("trap", pair_id, 0, n), _instance("twin", pair_id, k_twin, n)


FAMILY = Family(
    name=NAME,
    kind="method",
    rule="decision",
    summary="proportion_confint defaults to Wald, [0, 0] at k = 0; twin k ~ 5-30% of n",
    generate=generate,
    stratum="everyday",
)

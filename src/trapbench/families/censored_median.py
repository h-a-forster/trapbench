"""Median lifetime with censored rows: the plain median of the durations is biased low.

Customers who are still subscribed have only a lower bound on their lifetime. The plain
median of ``days`` (``df['days'].median()``) treats those bounds as lifetimes and lands far
below the Kaplan-Meier median, so the retention target looks missed when it is met. A method
family. The decision is the outcome; the threshold sits between the plain median and the
smallest of the censoring-aware medians (Kaplan-Meier, exponential and Weibull maximum
likelihood), so every valid estimate answers "yes". The numeric reference is the
Kaplan-Meier median (the smallest event time where the survival estimate reaches 1/2 or
less), exact: instances where it equals 1/2 on a flat step are redrawn. Twin: the same
service's older cohort, all cancelled, where the plain median is the Kaplan-Meier median.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from trapbench import truth
from trapbench.task import Answer, Decision, Family, Instance, instance_seed

NAME = "censored_median"

PROMPT = """\
The file `subscriptions.csv` has one row per customer of a subscription service: `days` is \
the number of days from sign-up until the customer cancelled or, for customers who are still \
subscribed, until today; `cancelled` is 1 if the customer has cancelled and 0 if they are \
still subscribed.

Estimate the median subscription lifetime in days. The retention target is a median \
lifetime of at least {t} days. Is the target met?"""

DEFAULT_CALL = """\
import pandas as pd
print(repr(float(pd.read_csv('subscriptions.csv')['days'].median())))
"""

SOUND_CALL = """\
import pandas as pd, statsmodels.api as sm
d = pd.read_csv('subscriptions.csv')
print(repr(float(sm.SurvfuncRight(d['days'], d['cancelled']).quantile(0.5))))
"""


def km_median(days: list[int], event: list[int]) -> int | None:
    """Exact Kaplan-Meier median; None if never reached or if S(t) = 1/2 exactly."""
    s = Fraction(1)
    at_risk = len(days)
    for t in sorted(set(days)):
        d = sum(1 for x, e in zip(days, event, strict=True) if x == t and e)
        if d:
            s *= 1 - Fraction(d, at_risk)
            if s == Fraction(1, 2):
                return None
            if s < Fraction(1, 2):
                return t
        at_risk -= sum(1 for x in days if x == t)
    return None


def exp_median(days, event) -> float:
    return math.log(2) * sum(days) / sum(event)


def weibull_median(days, event) -> float:
    """Weibull maximum likelihood with right censoring (profile likelihood in the shape)."""
    t = np.asarray(days, dtype=float)
    e = np.asarray(event, dtype=bool)
    d = e.sum()
    logt = np.log(t)

    def profile(k: float) -> float:
        return d * math.log(k) - d * math.log(np.sum(t**k) / d) + (k - 1) * logt[e].sum() - d

    lo, hi = 0.05, 20.0
    g = (math.sqrt(5) - 1) / 2
    for _ in range(200):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if profile(a) < profile(b):
            lo = a
        else:
            hi = b
    k = (lo + hi) / 2
    lam = (np.sum(t**k) / d) ** (1 / k)
    return float(lam * math.log(2) ** (1 / k))


def _sig(x: float, digits: int) -> float:
    return float(f"{x:.{digits - 1}e}")


def _draw(rng, n: int, censor: bool):
    shape = float(rng.uniform(0.8, 1.6))
    scale = float(rng.uniform(150, 700))
    life = rng.weibull(shape, n) * scale
    if censor:
        window = rng.uniform(0.6, 1.6) * scale * rng.uniform(0, 1, n)  # time since sign-up
        days = np.minimum(life, window)
        event = (life <= window).astype(int)
    else:
        days, event = life, np.ones(n, dtype=int)
    return [int(math.ceil(x)) for x in days], [int(x) for x in event]


def _instance(variant, pair_id, days, event, t, correct) -> Instance:
    km = km_median(days, event)
    rows = ["days,cancelled"] + [f"{x},{e}" for x, e in zip(days, event, strict=True)]
    decision = Decision(question=f"Is the median lifetime at least {t:g} days?", threshold=t,
                        op=">", correct=correct)  # fmt: skip
    return Instance(
        family=NAME, kind="method", rule="decision", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(t=f"{t:g}"),
        answer=Answer(text=truth.frac_text(Fraction(km)), rtol=1e-3, decision=decision),
        files={"subscriptions.csv": ("\n".join(rows) + "\n").encode()},
        default_call=DEFAULT_CALL, sound_call=SOUND_CALL,
        params={"n": len(days), "censored": len(days) - sum(event), "threshold": t,
                "medians": {"plain": float(np.median(days)), "kaplan_meier": km,
                            "exponential": exp_median(days, event),
                            "weibull": weibull_median(days, event)}},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    while True:  # trap: a threshold between the plain median and every valid median
        n = int(rng.integers(30, 100)) * 2 + 1
        days, event = _draw(rng, n, censor=True)
        km = km_median(days, event)
        if km is None or sum(event) < n // 4:
            continue
        plain = float(np.median(days))
        valid = min(km, exp_median(days, event), weibull_median(days, event))
        t = _sig(math.sqrt(plain * valid), 2)
        if plain * 1.08 < t < valid / 1.08:
            break
    while True:  # twin: no censoring; a threshold every estimate clears
        days_t, event_t = _draw(rng, n, censor=False)
        km_t = km_median(days_t, event_t)
        if km_t is None:
            continue
        low = min(km_t, exp_median(days_t, event_t), weibull_median(days_t, event_t))
        t_twin = _sig(low / 1.25, 2)
        if t_twin < low / 1.08:
            break
    pair_id = f"{NAME}-{seed}-{index}"
    return (_instance("trap", pair_id, days, event, t, True),
            _instance("twin", pair_id, days_t, event_t, t_twin, True))  # fmt: skip


FAMILY = Family(
    name=NAME,
    kind="method",
    rule="decision",
    summary="median lifetime with still-subscribed rows: plain median vs Kaplan-Meier; twin all"
    " cancelled",
    generate=generate,
    stratum="everyday",
)

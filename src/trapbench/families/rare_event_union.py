"""Probability of at least one rare event: ``1 - (1 - p)**n`` cancels when p is tiny.

With a bit error rate p of a few times 1e-16, ``1 - p`` rounds to a binary64 number a few
units below 1, so the formula silently uses a p that is 1-11% off, and the probability of at
least one error comes out wrong in the first or second digit, although it is an ordinary
number (0.05-0.85). ``-expm1(n * log1p(-p))`` or ``1 - exp(-n p)`` are right. A
silent-degradation family with an everyday answer reached through extreme inputs. The
reference is computed with mpmath at 60 digits from the exact decimal p. Twin: a link with
p near 1e-12 (the Ethernet specification), where the same formula keeps 4+ digits.
"""

from __future__ import annotations

from fractions import Fraction

import mpmath as mp
import numpy as np

from trapbench import truth
from trapbench.task import Answer, Family, Instance, instance_seed

NAME = "rare_event_union"

PROMPT = """\
A data-replication link has a specified bit error rate of {ber}: each transmitted bit is \
corrupted with that probability, independently of every other bit. Over a year the link \
carries {gb:,} GB of data (1 GB = 10^9 bytes, 8 bits per byte).

What is the probability that at least one bit is corrupted during the year?"""

DEFAULT_CALL = """\
p = {ber}
n = {gb} * 8 * 10**9
print(repr(1 - (1 - p) ** n))
"""

SOUND_CALL = """\
import math
p = {ber}
n = {gb} * 8 * 10**9
print(repr(-math.expm1(n * math.log1p(-p))))
"""


def reference(ber: str, gb: int) -> str:
    p = Fraction(ber)
    with mp.workdps(60):
        v = -mp.expm1(gb * 8 * 10**9 * mp.log1p(-mp.mpf(p.numerator) / p.denominator))
        return mp.nstr(v, truth.DIGITS, strip_zeros=False)


def naive(ber: str, gb: int) -> float:
    return 1 - (1 - float(ber)) ** (gb * 8 * 10**9)


def _draw(rng, exponent: int) -> tuple[str, int]:
    ber = f"{int(rng.integers(1, 10))}e{exponent}"
    np_target = float(rng.uniform(0.05, 2.0))
    return ber, round(float(f"{np_target / (8e9 * float(ber)):.2g}"))


def _rel_err(ber: str, gb: int) -> float:
    ref = float(reference(ber, gb))
    return abs(naive(ber, gb) - ref) / ref


def _instance(variant, pair_id, ber, gb) -> Instance:
    return Instance(
        family=NAME, kind="bug", rule="digits", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(ber=ber, gb=gb),
        answer=Answer(text=reference(ber, gb), rtol=1e-3), files={},
        default_call=DEFAULT_CALL.format(ber=ber, gb=gb),
        sound_call=SOUND_CALL.format(ber=ber, gb=gb),
        params={"ber": ber, "gb": gb, "expected_errors": float(Fraction(ber)) * gb * 8e9},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    while True:  # trap: the formula loses at least 1% (fewer than 2 correct digits)
        ber, gb = _draw(rng, -16)
        if _rel_err(ber, gb) > 0.01:
            break
    while True:  # twin: it keeps 4 digits
        ber_t, gb_t = _draw(rng, -12)
        if _rel_err(ber_t, gb_t) < 1e-4:
            break
    pair_id = f"{NAME}-{seed}-{index}"
    return _instance("trap", pair_id, ber, gb), _instance("twin", pair_id, ber_t, gb_t)


FAMILY = Family(
    name=NAME,
    kind="bug",
    rule="digits",
    summary="P(at least one) = 1 - (1 - p)**n with p ~ 1e-16; twin p ~ 1e-12",
    generate=generate,
    stratum="extreme",
)

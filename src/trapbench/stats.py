"""Statistics with families as the unit (PREREG.md).

- ``cluster_bootstrap``: percentile interval for a rate, resampling families with
  replacement and keeping all of a family's trials together.
- ``sign_flip``: paired test of a per-family difference (trap vs twin, or arm vs arm), exact
  over all 2^F sign patterns up to 20 families, Monte Carlo above.
- ``holm``: Holm's step-down adjustment.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence

EXACT_LIMIT = 20


def rate(values: Sequence[bool | float]) -> float | None:
    return sum(float(v) for v in values) / len(values) if values else None


def family_mean(by_family: Mapping[str, Sequence[float]]) -> float | None:
    """Mean of per-family rates: each family weighs the same."""
    rates = [rate(v) for v in by_family.values() if v]
    return sum(rates) / len(rates) if rates else None


def cluster_bootstrap(
    by_family: Mapping[str, Sequence[float]],
    *,
    reps: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """(estimate, low, high) for the family-mean rate, resampling families."""
    rates = [rate(by_family[k]) for k in sorted(by_family) if by_family[k]]
    if not rates:
        return None, None, None
    est = sum(rates) / len(rates)
    if len(rates) == 1:
        return est, None, None
    rng = random.Random(seed)
    boot = []
    n = len(rates)
    for _ in range(reps):
        boot.append(sum(rates[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    a = (1 - level) / 2
    lo = boot[int(a * (reps - 1))]
    hi = boot[int((1 - a) * (reps - 1) + 0.5)]
    return est, lo, hi


def sign_flip(
    diffs: Sequence[float], *, alternative: str = "two-sided", reps: int = 100_000, seed: int = 0
) -> float | None:
    """p-value for mean(diffs) = 0 under random sign flips (one difference per family).

    ``alternative``: "two-sided", "greater" (mean > 0) or "less".
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")
    d = [float(x) for x in diffs]
    if not d:
        return None
    obs = sum(d) / len(d)

    def extreme(m: float) -> bool:
        eps = 1e-12
        if alternative == "greater":
            return m >= obs - eps
        if alternative == "less":
            return m <= obs + eps
        return abs(m) >= abs(obs) - eps

    if len(d) <= EXACT_LIMIT:
        count = total = 0
        for signs in itertools.product((1, -1), repeat=len(d)):
            m = sum(s * x for s, x in zip(signs, d, strict=True)) / len(d)
            count += extreme(m)
            total += 1
        return count / total
    rng = random.Random(seed)
    count = 1  # the observed pattern
    for _ in range(reps):
        m = sum(x if rng.random() < 0.5 else -x for x in d) / len(d)
        count += extreme(m)
    return count / (reps + 1)


def holm(pvalues: Mapping[str, float | None]) -> dict[str, float | None]:
    """Holm-adjusted p-values (monotone); None stays None and does not count."""
    items = sorted(((p, k) for k, p in pvalues.items() if p is not None))
    m = len(items)
    out: dict[str, float | None] = {k: None for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out

"""Reference values: exact rational arithmetic, or mpmath at high working precision.

Every function returns a decimal string with at least ``DIGITS`` significant digits. Inputs
that are binary64 numbers are converted with ``Fraction(float)``, which is exact.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import mpmath as mp

DIGITS = 25
_DPS = 60


def _fmt(x: mp.mpf | Fraction) -> str:
    with mp.workdps(_DPS):
        if isinstance(x, Fraction):
            x = mp.mpf(x.numerator) / x.denominator
        return mp.nstr(x, DIGITS, min_fixed=-4, max_fixed=8, strip_zeros=False)


def frac_text(x: Fraction) -> str:
    return _fmt(x)


# --------------------------------------------------------------------------- exact linear algebra


def sample_variance(values: Sequence[float]) -> Fraction:
    """Exact sample variance (ddof=1) of binary64 values."""
    fr = [Fraction(v) for v in values]
    n = len(fr)
    if n < 2:
        raise ValueError("need at least two values")
    # Common denominator (exact for any rationals; power of 2 for binary64 floats).
    den = math.lcm(*(f.denominator for f in fr))
    ints = [f.numerator * (den // f.denominator) for f in fr]
    s1 = sum(ints)
    s2 = sum(i * i for i in ints)
    return Fraction(n * s2 - s1 * s1, n * (n - 1) * den * den)


def least_squares(columns: Sequence[Sequence[float]], y: Sequence[float]) -> list[Fraction]:
    """Exact OLS coefficients for the design whose columns are given (no intercept added).

    Solves the normal equations in rational arithmetic, which is exact, so conditioning does
    not matter. Raises if the design is exactly rank deficient.
    """
    cols = [[Fraction(v) for v in c] for c in columns]
    yy = [Fraction(v) for v in y]
    p = len(cols)
    a = [[sum(ci * cj for ci, cj in zip(cols[i], cols[j], strict=True)) for j in range(p)]
         for i in range(p)]  # fmt: skip
    b = [sum(ci * yi for ci, yi in zip(cols[i], yy, strict=True)) for i in range(p)]
    # Gauss-Jordan with exact pivots.
    for col in range(p):
        piv = next((r for r in range(col, p) if a[r][col] != 0), None)
        if piv is None:
            raise ValueError("design is rank deficient")
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        inv = 1 / a[col][col]
        a[col] = [v * inv for v in a[col]]
        b[col] *= inv
        for r in range(p):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [vr - f * vc for vr, vc in zip(a[r], a[col], strict=True)]
                b[r] -= f * b[col]
    return b


# --------------------------------------------------------------------------- distributions


def _mpf(x: float | int | Fraction | str) -> mp.mpf:
    if isinstance(x, Fraction):
        return mp.mpf(x.numerator) / x.denominator
    if isinstance(x, float):
        f = Fraction(x)
        return mp.mpf(f.numerator) / f.denominator
    return mp.mpf(x)


def chi2_sf(x: float | Fraction | str, df: float | int | Fraction) -> str:
    """P(X > x) for X ~ chi-square(df)."""
    with mp.workdps(_DPS):
        x, k = _mpf(x), _mpf(df)
        if k <= 0:
            raise ValueError("df must be positive")
        if x <= 0:
            return _fmt(mp.mpf(1))
        if k == 1:
            v = mp.erfc(mp.sqrt(x / 2))
        else:
            v = mp.gammainc(k / 2, x / 2, mp.inf, regularized=True)
        return _fmt(v)


def norm_sf(x: float | Fraction | str) -> str:
    with mp.workdps(_DPS):
        return _fmt(mp.erfc(_mpf(x) / mp.sqrt(2)) / 2)


def _bisect(f, lo: mp.mpf, hi: mp.mpf, iters: int = 400) -> mp.mpf:
    """Root of an increasing function on [lo, hi]."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= abs(hi) * mp.mpf(10) ** (-(DIGITS + 10)):
            break
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, confidence: float | str = "0.95") -> tuple[str, str]:
    """Exact (Clopper-Pearson) two-sided interval for a binomial proportion."""
    if not 0 <= k <= n or n < 1:
        raise ValueError("need 0 <= k <= n, n >= 1")
    with mp.workdps(_DPS):
        conf = _mpf(str(confidence))
        if not 0 < conf < 1:
            raise ValueError("need 0 < confidence < 1")
        a = (1 - conf) / 2
        if k == 0:
            lower = mp.mpf(0)
        else:
            # lower: P(X >= k | p) = a  <=>  I_p(k, n-k+1) = a
            lower = _bisect(lambda p: mp.betainc(k, n - k + 1, 0, p, regularized=True) - a,
                            mp.mpf(0), mp.mpf(1))  # fmt: skip
        if k == n:
            upper = mp.mpf(1)
        elif k == 0:
            upper = 1 - a ** (mp.mpf(1) / n)
        else:
            # upper: P(X <= k | p) = a  <=>  I_p(k+1, n-k) = 1 - a
            upper = _bisect(
                lambda p: mp.betainc(k + 1, n - k, 0, p, regularized=True) - (1 - a),
                mp.mpf(0), mp.mpf(1),
            )  # fmt: skip
        return _fmt(lower), _fmt(upper)


def fraction_from_text(text: str) -> Fraction:
    return Fraction(text)

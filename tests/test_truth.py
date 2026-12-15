from fractions import Fraction

import mpmath as mp
import pytest

from trapbench import truth


def test_sample_variance_exact():
    vals = [1e8 + 0.5, 1e8 + 1.5, 1e8 + 2.5]
    assert truth.sample_variance(vals) == Fraction(1)
    # Non-power-of-2 rationals require LCM, not max denominator.
    assert truth.sample_variance([Fraction(1, 2), Fraction(1, 3)]) == Fraction(1, 72)


def test_least_squares_exact():
    x = [0.0, 1.0, 2.0, 3.0]
    y = [1.0, 3.0, 5.0, 7.5]
    b = truth.least_squares([[1.0] * 4, x], y)
    assert b == [Fraction(9, 10), Fraction(43, 20)]


def test_clopper_pearson():
    lo, hi = truth.clopper_pearson(0, 250)
    assert lo == "0.0" or float(lo) == 0
    assert float(hi) == pytest.approx(1 - 0.025 ** (1 / 250), rel=1e-14)
    lo, hi = truth.clopper_pearson(5, 20)  # textbook: (0.0866, 0.4910)
    assert float(lo) == pytest.approx(0.08657, abs=5e-5)
    assert float(hi) == pytest.approx(0.49105, abs=5e-5)


def test_chi2_sf_df1_matches_normal_tail():
    with mp.workdps(40):
        z = mp.mpf(9)
        two_sided = mp.erfc(z / mp.sqrt(2))
    assert float(truth.chi2_sf(81, 1)) == pytest.approx(float(two_sided), rel=1e-15)
    assert float(truth.chi2_sf("4", 4)) == pytest.approx(3 * mp.exp(-2), rel=1e-15)
    assert float(truth.chi2_sf(0, 1)) == 1.0
    assert float(truth.chi2_sf(-1, 1)) == 1.0
    with pytest.raises(ValueError, match="df"):
        truth.chi2_sf(1, 0)
    with pytest.raises(ValueError, match="confidence"):
        truth.clopper_pearson(5, 10, 1.0)
    with pytest.raises(ValueError, match="confidence"):
        truth.clopper_pearson(5, 10, 95)
    assert float(truth.norm_sf(0)) == 0.5

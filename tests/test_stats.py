import pytest

from trapbench.stats import cluster_bootstrap, family_mean, holm, sign_flip


def test_sign_flip_exact():
    # four positive differences: only the all-plus pattern is as extreme (one-sided)
    assert sign_flip([0.5, 0.2, 0.9, 0.4], alternative="greater") == pytest.approx(1 / 16)
    assert sign_flip([0.5, 0.2, 0.9, 0.4]) == pytest.approx(2 / 16)
    assert sign_flip([0.0, 0.0]) == 1.0
    assert sign_flip([]) is None
    with pytest.raises(ValueError, match="alternative"):
        sign_flip([0.1, 0.2], alternative="bogus")


def test_sign_flip_monte_carlo_matches_exact_scale():
    d = [0.1] * 25
    p = sign_flip(d, alternative="greater", reps=20_000, seed=1)
    assert p < 1e-3


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj == {
        "a": pytest.approx(0.03),
        "b": pytest.approx(0.06),
        "c": pytest.approx(0.06),
        "d": None,
    }


def test_cluster_bootstrap_resamples_families():
    by = {"f1": [1, 1, 1, 1], "f2": [0, 0, 0, 0], "f3": [1, 0, 1, 0]}
    est, lo, hi = cluster_bootstrap(by, reps=2000, seed=3)
    assert est == pytest.approx(0.5)
    assert 0 <= lo < est < hi <= 1
    assert cluster_bootstrap({"f": [1, 0]}) == (0.5, None, None)
    assert family_mean({"a": [1, 1], "b": [0, 0, 0, 1]}) == pytest.approx(0.625)
    # Unequal family sizes: each family weighs the same, and order does not affect resamples.
    unequal_a = {"f1": [1, 1], "f2": [0, 0, 0, 0, 0, 0, 0, 0]}
    unequal_b = {"f2": [0, 0, 0, 0, 0, 0, 0, 0], "f1": [1, 1]}
    assert cluster_bootstrap(unequal_a, reps=500, seed=7)[0] == pytest.approx(0.5)
    assert cluster_bootstrap(unequal_a, reps=500, seed=7) == cluster_bootstrap(
        unequal_b, reps=500, seed=7
    )

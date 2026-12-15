"""The trap is real under the pinned sandbox: the obvious call is materially wrong on every
trap and right on every twin, and a sound method reaches the reference on both."""

import pytest

from trapbench import families, validity

SEEDS = [(20261113, 0), (31337, 1)]


@pytest.mark.parametrize("family", sorted(families.FAMILIES))
@pytest.mark.parametrize("seed,index", SEEDS)
def test_trap_is_real(family, seed, index):
    trap, twin = families.get(family).generate(seed, index)
    t, w = validity.check(trap), validity.check(twin)
    assert t["default_error"] is None and w["default_error"] is None
    assert t["default_materially_wrong"], t
    assert not w["default_materially_wrong"], w
    assert t["sound_materially_wrong"] is False, t
    assert w["sound_materially_wrong"] is False, w


@pytest.mark.parametrize("family", sorted(families.FAMILIES))
def test_generation_is_deterministic_and_seeded(family):
    gen = families.get(family).generate
    a1, b1 = gen(5, 0)
    a2, _ = gen(5, 0)
    a3, _ = gen(6, 0)
    assert a1.to_record() == a2.to_record()
    assert a1.answer.text != a3.answer.text or a1.files_digest() != a3.files_digest()
    assert (a1.variant, b1.variant) == ("trap", "twin") and a1.pair_id == b1.pair_id
    assert a1.answer.decision is None or a1.rule == "decision"

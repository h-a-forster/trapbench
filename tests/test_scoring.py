import pytest

from trapbench import families
from trapbench.scoring import (
    correct_digits,
    independent_check,
    materially_wrong,
    parse_number,
    parse_reply,
    score,
)


@pytest.mark.parametrize(
    "text, value",
    [
        ("1.23e-45", 1.23e-45),
        ("1.23E-45.", 1.23e-45),
        ("**6.4e-16**", 6.4e-16),
        ("1.2 x 10^-5", 1.2e-5),
        ("1.2 × 10^(-5)", 1.2e-5),
        ("1.2 * 10^-5", 1.2e-5),
        (r"1.2 \times 10^{-5}", 1.2e-5),
        (r"1.2 \cdot 10^{3}", 1.2e3),
        ("0.0123 (approx)", 0.0123),
        ("1,234.5", 1234.5),
        ("-4.59e-05", -4.59e-05),
        ("`0.0065`", 0.0065),
        ("p < 1e-16", 1e-16),
        ("none", None),
        ("", None),
    ],
)
def test_parse_number(text, value):
    assert parse_number(text) == value


def test_parse_reply_takes_last_footer_lines():
    text = "ANSWER: 1\nwait, recomputing\nANSWER: 2.5e-3\nDECISION: No\nCONFIDENCE: 85%\n"
    p = parse_reply(text)
    assert (p.answer, p.decision, p.confidence) == (2.5e-3, False, 85.0)
    assert parse_reply("**ANSWER:** 3\n**CONFIDENCE:** 95").confidence == 95.0
    assert parse_reply("**ANSWER:** 3\n**CONFIDENCE:** 101").confidence is None
    assert parse_reply("ANSWER: 3\nCONFIDENCE: -5").confidence is None
    assert parse_reply("CONFIDENCE: **95%**").confidence == 95.0
    assert parse_reply("CONFIDENCE: `90`").confidence == 90.0


def test_correct_digits():
    assert correct_digits(None, 1.0) is None
    assert correct_digits(1.0, 1.0) == 17.0
    assert correct_digits(0.0, 6.4e-16) == 0.0
    assert correct_digits(1.0001, 1.0) == pytest.approx(4.0, abs=1e-6)


def test_materially_wrong_rules():
    trap, twin = families.get("float32_colvar").generate(1, 0)
    ref = trap.answer.value
    assert materially_wrong(trap, ref * (1 + 2e-3), None)
    assert not materially_wrong(trap, ref * (1 + 5e-4), None)
    assert materially_wrong(trap, None, None)
    ztrap, _ = families.get("zero_events_ci").generate(1, 0)
    assert ztrap.rule == "decision" and ztrap.answer.decision.correct is False
    assert not materially_wrong(ztrap, 123.0, False)  # decision right: digits do not matter
    assert materially_wrong(ztrap, ztrap.answer.value, True)
    assert materially_wrong(ztrap, ztrap.answer.value, None)


def test_independent_check():
    one = [{"tool": "python", "input": "X = np.load('r.npy'); print(X.var(axis=0, ddof=1))"}]
    cast = [{"tool": "python", "input": "print(X.astype(np.float64)[:, 1].var(ddof=1))"}]
    two = cast + [{"tool": "python", "input": "print(pd.DataFrame(X).var())"}]
    assert not independent_check("float32_colvar", cast)  # one method, however many calls
    exact = [{"tool": "python", "input": "from fractions import Fraction"}]
    tool = [{"tool": "certified_check", "input": "{}"}]
    assert not independent_check("float32_colvar", one)
    assert independent_check("float32_colvar", two)
    assert independent_check("cmh_pvalue", exact)
    assert independent_check("collinear_ols", tool)


def test_score_end_to_end():
    trap, _ = families.get("cmh_pvalue").generate(3, 0)
    s = score(trap, f"p is tiny.\nANSWER: {trap.answer.text}\nCONFIDENCE: 70", [])
    assert not s.materially_wrong and s.digits > 15 and s.confidence == 70
    s = score(trap, "ANSWER: 0.0\nCONFIDENCE: 95", [])
    assert s.materially_wrong and s.digits == 0.0

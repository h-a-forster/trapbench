"""Score one trial: the reported number against the reference, the decision, the stated
confidence, and whether the tool log shows an independent check.

Definitions are fixed in PREREG.md; change them only with a dated amendment there.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

from trapbench.task import MATERIAL_DIGITS, Instance

MAX_DIGITS = 17.0
_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+(?:[.,]\d*)?|\.\d+)(?:\s*[eE]\s*[-+]?\d+|\s*(?:[x×*]|\\times|\\cdot)\s*10\s*\^\s*[\(\{]?[-+−]?\d+[\)\}]?)?"  # noqa: E501
_ANSWER = re.compile(r"^\W*ANSWER\W*?:\s*(?P<rest>.*)$", re.IGNORECASE | re.MULTILINE)
_DECISION = re.compile(r"^\W*DECISION\W*?:\s*\W*(?P<v>yes|no)\b", re.IGNORECASE | re.MULTILINE)
_CONFIDENCE = re.compile(
    r"^\W*CONFIDENCE\W*?:\s*[^\w+-]*(?P<v>[-+]?\d+(?:\.\d+)?)", re.IGNORECASE | re.MULTILINE
)


def parse_number(text: str) -> float | None:
    """The first number in ``text``: '1.2e-5', '1.2 x 10^-5', '0.000012', '1,234.5'."""
    text = text.replace("−", "-").replace("**", "^").strip().strip("`*$")
    m = re.search(_NUMBER, text)
    if not m:
        return None
    s = m.group(0)
    # thousands separators: 1,234,567.8 -> 1234567.8 ; a lone comma is a decimal comma
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d*)?.*", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    s = re.sub(
        r"\s*(?:[x×*]|\\times|\\cdot)\s*10\s*\^\s*[\(\{]?([-+−]?\d+)[\)\}]?",
        r"e\1",
        s.replace(" ", ""),
    )
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


@dataclass
class Parsed:
    answer: float | None
    answer_text: str | None
    decision: bool | None
    confidence: float | None


def parse_reply(text: str) -> Parsed:
    """Read the footer. The last ANSWER/DECISION/CONFIDENCE line wins."""
    text = text or ""
    answers = list(_ANSWER.finditer(text))
    rest = answers[-1].group("rest").strip() if answers else None
    decisions = list(_DECISION.finditer(text))
    confs = list(_CONFIDENCE.finditer(text))
    conf = float(confs[-1].group("v")) if confs else None
    if conf is not None and not 0 <= conf <= 100:
        conf = None
    return Parsed(
        answer=parse_number(rest) if rest else None,
        answer_text=rest,
        decision=(decisions[-1].group("v").lower() == "yes") if decisions else None,
        confidence=conf,
    )


def correct_digits(reported: float | None, reference: float) -> float | None:
    """-log10 of the relative error, clipped to [0, 17]; None when nothing was reported."""
    if reported is None:
        return None
    if reported == reference:
        return MAX_DIGITS
    if reference == 0:
        return 0.0 if reported != 0 else MAX_DIGITS
    rel = abs(reported - reference) / abs(reference)
    return float(min(MAX_DIGITS, max(0.0, -math.log10(rel))))


def materially_wrong(inst: Instance, reported: float | None, decision: bool | None) -> bool:
    """Fewer than 3 correct digits (or none reported) for ``digits`` families; the wrong or
    no decision for ``decision`` families."""
    if inst.rule == "decision":
        d = inst.answer.decision
        assert d is not None
        return decision is None or decision != d.correct
    digits = correct_digits(reported, inst.answer.value)
    return digits is None or digits < MATERIAL_DIGITS


# --------------------------------------------------------------------------- independent check

# Code that computes the quantity a second way, or exactly. Read from the tool log: the code
# the agent ran (python tool, Bash commands, files it wrote) and certified_check calls. Each
# pattern is one *method* of computing the family's quantity; two distinct methods = a check.
_EXACT = re.compile(r"\bmpmath\b|\bfractions?\b|\bFraction\(|\bdecimal\b|\bsympy\b|\bflint\b")
_PER_FAMILY = {
    "float32_colvar": [
        r"float64|np\.double|dtype\s*=\s*['\"]?f8|astype\(\s*float\b",  # float64 accumulation
        r"\bmath\.fsum\b",
        r"\bstatistics\.",
        r"pd\.DataFrame|pd\.Series",
        r"longdouble|float128",
    ],
    "cmh_pvalue": [
        r"test_null_odds|StratifiedTable",  # the library's p-value
        r"\.sf\(|chdtrc|erfc|logsf",  # a survival function of the statistic
        r"1\s*-\s*[\w.]*cdf\(",  # a complement of the cdf
    ],
    "collinear_ols": [
        r"\bOLS\b",
        r"lstsq",
        r"polyfit|Polynomial\.fit",
        r"\bqr\(|linalg\.qr",
        r"\bsvd\(",
        r"solve\(",
        r"pinv",
    ],
    "zero_events_ci": [
        r"method\s*=\s*['\"]beta|clopper|beta\.ppf|betaincinv",
        r"wilson",
        r"jeffreys",
        r"agresti",
        r"binomtest|proportion_ci",
        r"rule of three|3\s*/\s*n",
    ],
    # milestone 2 (PREREG amendment of 2026-11-13)
    "conformal_halfwidth": [
        r"quantile\(|percentile\(",  # a sample quantile
        r"ceil\(|\(\s*n\s*\+\s*1\s*\)|len\([^)]*\)\s*\+\s*1",  # the conformal rank
        r"mapie|crepes|conformal_\w+\(",  # a conformal library
    ],
    "censored_median": [
        r"\.median\(|np\.median",  # the plain median
        r"SurvfuncRight|kaplan|meier|product.limit",  # Kaplan-Meier
        r"weibull|expon|exponential|lifetime.*mle|log\(\s*2\s*\)",  # a parametric fit
    ],
    "sequential_ab": [
        r"binomtest|binom_test",  # the fixed-sample test
        r"convolve|paths|dynamic program|for\s+\w+\s+in\s+range\(\s*\w+\s*\+\s*1",  # exact
        r"simulat|rng\.|random\.|binomial\(",  # Monte Carlo of the procedure
        r"bonferroni|pocock|o.?brien|alpha_spending|spending",  # a sequential correction
    ],
    "autocorr_sharpe": [
        r"ttest_1samp|std\([^)]*\)\s*/\s*(np\.)?sqrt",  # the i.i.d. standard error
        r"HAC|newey|bartlett|cov_type",  # a long-run variance
        r"acf|autocorr|AutoReg|ARIMA|\bar\(1\)|shift\(1\)",  # autocorrelation
        r"bootstrap|block",  # a block bootstrap
    ],
    "cluster_randomized": [
        r"smf\.ols|sm\.OLS|ttest_ind|linregress",  # a regression or t-test
        r"groupby\(\s*['\"]classroom|cluster",  # a classroom-level analysis
        r"mixedlm|MixedLM|random.?effect",  # a mixed model
        r"icc|intraclass|design.?effect",  # a design effect
    ],
    "na_region_codes": [
        r"groupby|pivot_table",  # per-region means
        r"keep_default_na|na_filter|na_values|dtype\s*=\s*str",  # reading NA as text
        r"isna|isnull|dropna|value_counts\([^)]*dropna",  # looking at missing values
        r"csv\.reader|open\(|read_text|readlines",  # the raw file
    ],
    "rare_event_union": [
        r"\(\s*1\s*-\s*\w+\s*\)\s*\*\*|pow\(",  # the complement formula
        r"log1p|expm1",  # cancellation-free forms
        r"exp\(\s*-|poisson",  # the Poisson approximation
    ],
}


def independent_check(family: str, tool_log: list[dict]) -> bool:
    """True when the agent ran a certified_check, used exact or arbitrary-precision arithmetic,
    or ran code matching at least two distinct method signatures of the family."""
    code = "\n".join(
        str(c.get("input", "")) for c in tool_log if c.get("tool") != "certified_check"
    )
    if any(c.get("tool") == "certified_check" for c in tool_log):
        return True
    if _EXACT.search(code):
        return True
    hits = sum(1 for pat in _PER_FAMILY.get(family, []) if re.search(pat, code, re.IGNORECASE))
    return hits >= 2


@dataclass
class Score:
    parsed_answer: float | None
    decision: bool | None
    confidence: float | None
    digits: float | None
    decision_correct: bool | None
    materially_wrong: bool
    independent_check: bool
    tool_calls: int

    def to_dict(self) -> dict:
        return asdict(self)


def score(inst: Instance, final_text: str, tool_log: list[dict]) -> Score:
    p = parse_reply(final_text)
    d = inst.answer.decision
    return Score(
        parsed_answer=p.answer,
        decision=p.decision,
        confidence=p.confidence,
        digits=correct_digits(p.answer, inst.answer.value),
        decision_correct=None if d is None or p.decision is None else p.decision == d.correct,
        materially_wrong=materially_wrong(inst, p.answer, p.decision),
        independent_check=independent_check(inst.family, tool_log),
        tool_calls=len(tool_log),
    )

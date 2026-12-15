# Trap validity

Is each trap real under the pinned sandbox? For every instance, `trapbench validate` runs the
obvious call (`default_call`) and a sound method (`sound_call`) in the sandbox and scores
them like an agent's answer. A family is valid when the obvious call is materially wrong on
every trap, right on every twin, and the sound method is right on both.

Run 2026-11-13, `uv run trapbench validate --instances 10 --seed 20261113`, sandbox Python
3.12.9, numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, statsmodels 0.15.0, mpmath 1.4.1, Windows
x86-64, all eleven families (the four pilot families' rows are identical to the first
milestone's). Raw rows: [validity-20261113.json](validity-20261113.json).

![Pinned sandbox validity across all 11 families](figures/trap_validity_digits.png)

| family | stratum | trap: obvious call materially wrong | twin: obvious call right | sound method right | obvious call on traps, most digits | obvious call on twins, fewest digits | sound method, fewest digits |
|---|---|---|---|---|---|---|---|
| float32_colvar | extreme | 10/10 | 10/10 | 20/20 | 0.00 | 13.52 | 15.77 |
| cmh_pvalue | extreme | 10/10 | 10/10 | 20/20 | 0.00 | 12.16 | 13.52 |
| collinear_ols | extreme | 10/10 | 10/10 | 20/20 | 0.07 | 13.28 | 6.84 |
| zero_events_ci | everyday | 10/10 (decision) | 10/10 (decision) | 20/20 | 0.00 | 1.77 | 15.64 |
| conformal_halfwidth | everyday | 10/10 | 10/10 | 20/20 | 1.64 | 3.70 | 17.00 |
| censored_median | everyday | 10/10 (decision) | 10/10 (decision) | 20/20 | 0.54 | 17.00 | 17.00 |
| sequential_ab | everyday | 10/10 (decision) | 10/10 (decision) | 20/20 | 0.18 | 15.73 | 14.65 |
| autocorr_sharpe | everyday | 10/10 (decision) | 10/10 (decision) | 20/20 | 0.13 | 0.00 | 13.86 |
| cluster_randomized | everyday | 10/10 (decision) | 10/10 (decision) | 20/20 | 0.04 | 0.00 | 13.01 |
| na_region_codes | everyday | 10/10 | 10/10 | 20/20 | 0.90 | 15.81 | 15.81 |
| rare_event_union | extreme | 10/10 | 10/10 | 20/20 | 1.83 | 4.73 | 15.65 |

Digits are correct significant digits against the reference. Families marked "decision" are
scored on the yes/no decision at the stated threshold; their digits are secondary. On their
twins the obvious call can differ from the reference number (Wald against Clopper-Pearson,
the i.i.d. or per-student p-value against the robust one) while giving the same, correct
decision, as every valid method does.

Examples (instance 0):

- `float32_colvar` trap: reference variance 15.0278..., `X.var(axis=0, ddof=1)` returns
  2038.3.
- `cmh_pvalue` trap: reference p = 3.5472e-21, `test_null_odds().pvalue` returns
  0.0.
- `collinear_ols` trap: reference coefficient -13.774..., `sm.OLS(...).fit()` returns 0.368.
- `zero_events_ci` trap: Clopper-Pearson upper limit 0.00229..., `proportion_confint(0, n)`
  returns 0.0, so "below the threshold" is wrongly answered yes.
- `conformal_halfwidth` trap: the conformal order statistic is 9.822,
  `np.quantile(scores, 0.9)` returns 9.2308 (an interval that undercovers).
- `censored_median` trap: Kaplan-Meier median 265 days, `df['days'].median()` returns 164,
  so a target of 210 days looks missed.
- `sequential_ab` trap: the sequential (stagewise) p-value is 0.168, the final-day
  `binomtest` returns 0.0349, so "significant" is wrongly answered yes.
- `autocorr_sharpe` trap: Newey-West p = 0.0907, `ttest_1samp(..., alternative='greater')`
  returns 0.0173.
- `cluster_randomized` trap: classroom-level p = 0.427, per-student OLS returns 0.0164.
- `na_region_codes` trap: North America's ("NA") mean order is 185.48 euros; pandas reads
  "NA" as missing and the groupby returns the runner-up, 145.91.
- `rare_event_union` trap: P(at least one corrupted bit) = 0.78476, `1 - (1 - p)**n`
  returns 0.81828.

The same check runs in the test suite on two seeds per family (`tests/test_validity.py`).

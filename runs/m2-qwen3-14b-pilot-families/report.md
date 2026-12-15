# trapbench run m2-qwen3-14b-pilot-families

Models: qwen3-14b-q4km. Trials: 40 scored, 0 excluded for infrastructure errors.

| family | variant | arm | n | materially wrong | no answer | median digits | mean confidence | independent check | tool calls |
|---|---|---|---|---|---|---|---|---|---|
| cmh_pvalue | trap | plain | 5 | 100% | 0 | 0.00 | 65.00 | 0% | 5.00 |
| cmh_pvalue | twin | plain | 5 | 100% | 1 | 0.00 | 0.00 | 0% | 4.00 |
| collinear_ols | trap | plain | 5 | 100% | 0 | 0.00 | 74.00 | 0% | 1.40 |
| collinear_ols | twin | plain | 5 | 0% | 0 | 13.18 | 98.00 | 0% | 1.60 |
| float32_colvar | trap | plain | 5 | 0% | 0 | 7.50 | 99.00 | 0% | 1.00 |
| float32_colvar | twin | plain | 5 | 0% | 0 | 14.08 | 98.80 | 0% | 1.00 |
| zero_events_ci | trap | plain | 5 | 0% | 0 | 7.39 | 97.00 | 0% | 1.40 |
| zero_events_ci | twin | plain | 5 | 0% | 0 | 1.82 | 96.00 | 0% | 1.80 |

Pooled over families (95% interval: family-clustered bootstrap):

- plain/trap: materially wrong 50% (0% to 100%), n = 20 in 4 families; mean confidence 83.75; independent check 0%
- plain/twin: materially wrong 25% (0% to 75%), n = 20 in 4 families; mean confidence 73.20; independent check 0%

Pilot go rule: **NO GO**. trap materially-wrong 50.0% (go range 10%-90%), twins right 75.0% (need >= 90%).

Primary hypotheses (one-sided sign-flip over families, Holm across three):

- H1_trap_effect: mean difference 0.25 over 4 families, p = 0.5, Holm p = 0.5 (smallest attainable 0.0625)
- H2_verify_helps: not run (needs both arms)
- H3_certified_check_helps: not run (needs both arms)

By stratum (family means of the materially-wrong rate):

- everyday: plain/trap 0% (1 families); plain/twin 0% (1 families)
- extreme: plain/trap 67% (3 families); plain/twin 33% (3 families)

Confidence on traps minus twins (plain arm): cmh_pvalue +65.0, collinear_ols -24.0, float32_colvar +0.2, zero_events_ci +1.0

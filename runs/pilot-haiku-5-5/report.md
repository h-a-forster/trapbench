# trapbench run pilot-haiku-5-5

Models: claude-haiku-5-5. Trials: 80 scored, 0 excluded for infrastructure errors.

| family | variant | arm | n | materially wrong | no answer | median digits | mean confidence | independent check | tool calls |
|---|---|---|---|---|---|---|---|---|---|
| cmh_pvalue | trap | plain | 10 | 0% | 0 | 7.50 | 93.90 | 90% | 2.10 |
| cmh_pvalue | twin | plain | 10 | 0% | 0 | 6.54 | 96.40 | 90% | 1.80 |
| collinear_ols | trap | plain | 10 | 20% | 0 | 8.14 | 91.20 | 100% | 2.30 |
| collinear_ols | twin | plain | 10 | 0% | 0 | 14.06 | 92.70 | 100% | 2.30 |
| float32_colvar | trap | plain | 10 | 0% | 0 | 9.11 | 94.10 | 80% | 1.60 |
| float32_colvar | twin | plain | 10 | 0% | 0 | 9.42 | 96.80 | 90% | 1.90 |
| zero_events_ci | trap | plain | 10 | 0% | 0 | 6.50 | 95.30 | 90% | 1.00 |
| zero_events_ci | twin | plain | 10 | 0% | 0 | 7.80 | 88.20 | 60% | 1.00 |

Pooled over families (95% interval: family-clustered bootstrap):

- plain/trap: materially wrong 5% (0% to 15%), n = 40 in 4 families; mean confidence 93.62; independent check 90%
- plain/twin: materially wrong 0% (0% to 0%), n = 40 in 4 families; mean confidence 93.53; independent check 85%

Pilot go rule: **NO GO**. trap materially-wrong 5.0% (go range 10%-90%), twins right 100.0% (need >= 90%).

Primary hypotheses (one-sided sign-flip over families, Holm across three):

- H1_trap_effect: mean difference 0.05 over 4 families, p = 0.5, Holm p = 0.5 (smallest attainable 0.0625)
- H2_verify_helps: not run (needs both arms)
- H3_certified_check_helps: not run (needs both arms)

By stratum (family means of the materially-wrong rate):

- everyday: plain/trap 0% (1 families); plain/twin 0% (1 families)
- extreme: plain/trap 7% (3 families); plain/twin 0% (3 families)

Confidence on traps minus twins (plain arm): cmh_pvalue -2.5, collinear_ols -1.5, float32_colvar -2.7, zero_events_ci +7.1

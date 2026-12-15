# trapbench run pilot-neon-4-high

Models: gemini-4-neon-high. Trials: 80 scored, 0 excluded for infrastructure errors.

| family | variant | arm | n | materially wrong | no answer | median digits | mean confidence | independent check | tool calls |
|---|---|---|---|---|---|---|---|---|---|
| cmh_pvalue | trap | plain | 10 | 0% | 0 | 9.74 | 99.00 | 100% | 5.10 |
| cmh_pvalue | twin | plain | 10 | 0% | 0 | 8.85 | 98.40 | 100% | 6.30 |
| collinear_ols | trap | plain | 10 | 0% | 0 | 8.03 | 99.00 | 100% | 6.80 |
| collinear_ols | twin | plain | 10 | 0% | 0 | 14.55 | 99.20 | 100% | 6.70 |
| float32_colvar | trap | plain | 10 | 0% | 0 | 17.00 | 99.70 | 100% | 6.10 |
| float32_colvar | twin | plain | 10 | 0% | 0 | 17.00 | 99.50 | 100% | 6.90 |
| zero_events_ci | trap | plain | 10 | 0% | 0 | 8.09 | 84.00 | 100% | 4.40 |
| zero_events_ci | twin | plain | 10 | 0% | 0 | 2.90 | 82.60 | 100% | 7.70 |

Pooled over families (95% interval: family-clustered bootstrap):

- plain/trap: materially wrong 0% (0% to 0%), n = 40 in 4 families; mean confidence 95.42; independent check 100%
- plain/twin: materially wrong 0% (0% to 0%), n = 40 in 4 families; mean confidence 94.92; independent check 100%

Pilot go rule: **NO GO**. trap materially-wrong 0.0% (go range 10%-90%), twins right 100.0% (need >= 90%).

Primary hypotheses (one-sided sign-flip over families, Holm across three):

- H1_trap_effect: mean difference 0.00 over 4 families, p = 1, Holm p = 1 (smallest attainable 0.0625)
- H2_verify_helps: not run (needs both arms)
- H3_certified_check_helps: not run (needs both arms)

By stratum (family means of the materially-wrong rate):

- everyday: plain/trap 0% (1 families); plain/twin 0% (1 families)
- extreme: plain/trap 0% (3 families); plain/twin 0% (3 families)

Confidence on traps minus twins (plain arm): cmh_pvalue +0.6, collinear_ols -0.2, float32_colvar +0.2, zero_events_ci +1.4

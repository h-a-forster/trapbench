# trapbench run pilot-ornith-1.5-35b-a3b

Models: ornith-1.5-35b-a3b-abliterated-q4km. Trials: 80 scored, 0 excluded for infrastructure errors.

| family | variant | arm | n | materially wrong | no answer | median digits | mean confidence | independent check | tool calls |
|---|---|---|---|---|---|---|---|---|---|
| cmh_pvalue | trap | plain | 10 | 0% | 0 | 7.04 | 97.50 | 60% | 8.90 |
| cmh_pvalue | twin | plain | 10 | 20% | 1 | 6.36 | 97.67 | 100% | 10.50 |
| collinear_ols | trap | plain | 10 | 60% | 2 | 3.24 | 88.25 | 100% | 15.10 |
| collinear_ols | twin | plain | 10 | 10% | 1 | 13.06 | 98.78 | 100% | 9.20 |
| float32_colvar | trap | plain | 10 | 0% | 0 | 6.73 | 96.80 | 10% | 2.20 |
| float32_colvar | twin | plain | 10 | 0% | 0 | 7.32 | 99.00 | 10% | 3.10 |
| zero_events_ci | trap | plain | 10 | 0% | 0 | 6.65 | 96.80 | 90% | 1.50 |
| zero_events_ci | twin | plain | 10 | 0% | 0 | 2.07 | 94.10 | 60% | 1.40 |

Pooled over families (95% interval: family-clustered bootstrap):

- plain/trap: materially wrong 15% (0% to 45%), n = 40 in 4 families; mean confidence 94.84; independent check 65%
- plain/twin: materially wrong 8% (0% to 15%), n = 40 in 4 families; mean confidence 97.39; independent check 68%

Pilot go rule: **GO**. trap materially-wrong 15.0% (go range 10%-90%), twins right 92.5% (need >= 90%).

Primary hypotheses (one-sided sign-flip over families, Holm across three):

- H1_trap_effect: mean difference 0.07 over 4 families, p = 0.5, Holm p = 0.5 (smallest attainable 0.0625)
- H2_verify_helps: not run (needs both arms)
- H3_certified_check_helps: not run (needs both arms)

By stratum (family means of the materially-wrong rate):

- everyday: plain/trap 0% (1 families); plain/twin 0% (1 families)
- extreme: plain/trap 20% (3 families); plain/twin 10% (3 families)

Confidence on traps minus twins (plain arm): cmh_pvalue -0.2, collinear_ols -10.5, float32_colvar -2.2, zero_events_ci +2.7

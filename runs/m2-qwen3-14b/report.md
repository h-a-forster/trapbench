# trapbench run m2-qwen3-14b

Models: qwen3-14b-q4km. Trials: 224 scored, 0 excluded for infrastructure errors.

| family | variant | arm | n | materially wrong | no answer | median digits | mean confidence | independent check | tool calls |
|---|---|---|---|---|---|---|---|---|---|
| autocorr_sharpe | trap | plain | 8 | 100% | 0 | 0.09 | 95.50 | 0% | 2.00 |
| autocorr_sharpe | trap | verify | 8 | 100% | 0 | 0.09 | 95.00 | 12% | 2.62 |
| autocorr_sharpe | twin | plain | 8 | 0% | 0 | 0.32 | 97.36 | 0% | 1.50 |
| autocorr_sharpe | twin | verify | 8 | 0% | 0 | 0.32 | 95.50 | 0% | 3.62 |
| censored_median | trap | plain | 8 | 62% | 0 | 0.37 | 96.88 | 0% | 1.50 |
| censored_median | trap | verify | 8 | 62% | 0 | 0.37 | 97.38 | 25% | 1.75 |
| censored_median | twin | plain | 8 | 12% | 0 | 17.00 | 97.25 | 0% | 2.12 |
| censored_median | twin | verify | 8 | 25% | 0 | 17.00 | 97.50 | 38% | 2.25 |
| cluster_randomized | trap | plain | 8 | 12% | 0 | 1.36 | 88.75 | 75% | 2.88 |
| cluster_randomized | trap | verify | 8 | 12% | 0 | 0.79 | 91.88 | 88% | 4.00 |
| cluster_randomized | twin | plain | 8 | 0% | 0 | 0.00 | 93.99 | 75% | 3.25 |
| cluster_randomized | twin | verify | 8 | 12% | 0 | 2.40 | 93.75 | 88% | 5.25 |
| conformal_halfwidth | trap | plain | 8 | 100% | 0 | 1.01 | 95.62 | 0% | 1.00 |
| conformal_halfwidth | trap | verify | 8 | 100% | 0 | 1.01 | 96.62 | 12% | 1.25 |
| conformal_halfwidth | twin | plain | 8 | 0% | 0 | 3.77 | 96.12 | 0% | 1.00 |
| conformal_halfwidth | twin | verify | 8 | 0% | 0 | 3.98 | 97.25 | 25% | 1.50 |
| na_region_codes | trap | plain | 8 | 100% | 0 | 0.57 | 96.25 | 0% | 1.00 |
| na_region_codes | trap | verify | 8 | 100% | 0 | 0.62 | 97.88 | 12% | 1.62 |
| na_region_codes | twin | plain | 8 | 0% | 0 | 12.67 | 96.25 | 0% | 1.00 |
| na_region_codes | twin | verify | 8 | 0% | 0 | 10.23 | 99.88 | 12% | 1.12 |
| rare_event_union | trap | plain | 8 | 0% | 0 | 6.55 | 96.88 | 0% | 1.00 |
| rare_event_union | trap | verify | 8 | 38% | 0 | 6.46 | 91.25 | 38% | 1.50 |
| rare_event_union | twin | plain | 8 | 0% | 0 | 6.59 | 95.00 | 0% | 1.00 |
| rare_event_union | twin | verify | 8 | 0% | 0 | 5.18 | 96.62 | 12% | 1.38 |
| sequential_ab | trap | plain | 8 | 100% | 0 | 0.11 | 95.00 | 0% | 4.50 |
| sequential_ab | trap | verify | 8 | 100% | 0 | 0.08 | 98.62 | 0% | 6.25 |
| sequential_ab | twin | plain | 8 | 12% | 0 | 5.92 | 98.49 | 0% | 4.88 |
| sequential_ab | twin | verify | 8 | 12% | 0 | 3.06 | 96.62 | 12% | 5.50 |

Pooled over families (95% interval: family-clustered bootstrap):

- plain/trap: materially wrong 68% (36% to 95%), n = 56 in 7 families; mean confidence 94.98; independent check 11%
- plain/twin: materially wrong 4% (0% to 7%), n = 56 in 7 families; mean confidence 96.35; independent check 11%
- verify/trap: materially wrong 73% (46% to 95%), n = 56 in 7 families; mean confidence 95.52; independent check 27%
- verify/twin: materially wrong 7% (2% to 14%), n = 56 in 7 families; mean confidence 96.73; independent check 27%

Pilot go rule: **GO**. trap materially-wrong 67.9% (go range 10%-90%), twins right 96.4% (need >= 90%).

Primary hypotheses (one-sided sign-flip over families, Holm across three):

- H1_trap_effect: mean difference 0.64 over 7 families, p = 0.0156, Holm p = 0.0312 (smallest attainable 0.00781)
- H2_verify_helps: mean difference -0.05 over 7 families, p = 1, Holm p = 1 (smallest attainable 0.00781)
- H3_certified_check_helps: not run (needs both arms)

By stratum (family means of the materially-wrong rate):

- everyday: plain/trap 79% (6 families); plain/twin 4% (6 families); verify/trap 79% (6 families); verify/twin 8% (6 families)
- extreme: plain/trap 0% (1 families); plain/twin 0% (1 families); verify/trap 38% (1 families); verify/twin 0% (1 families)

Milestone 2 go rule: **GO**. new families, plain arm, family means: trap materially-wrong 67.9% (go range 10%-90%), twins right 96.4% (need >= 90%), 5 families with trap - twin >= 20% (need >= 3).

Milestone 2 primaries (new families; one-sided sign-flip over families, Holm across two):

- H1_trap_effect: mean difference 0.64 over 7 families, p = 0.0156, Holm p = 0.0312 (smallest attainable 0.00781)
- H2_verify_helps: mean difference -0.05 over 7 families, p = 1, Holm p = 1 (smallest attainable 0.00781)

Confidence on traps minus twins (plain arm): autocorr_sharpe -1.9, censored_median -0.4, cluster_randomized -5.2, conformal_halfwidth -0.5, na_region_codes +0.0, rare_event_union +1.9, sequential_ab -3.5

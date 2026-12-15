# Results

Every number below is computed directly from the committed run artefacts via `trapbench report` (which rescores every trial from its saved `final.txt` and `tool_log.json` against the exact regenerated reference, never editing `trials.jsonl`). Figures are generated from the committed JSON files by `scripts/make_figures.py`.

![Overview of all 504 committed trials across five runs](figures/cross_run_overview.png)

## Summary across all committed runs

| Run | Date | Model | Grid | Arm | Traps materially wrong (95% CI) | Twins materially wrong (95% CI) | Mean conf (trap / twin) | Indep. check (trap / twin) | Pre-registered go rule |
|---|---|---|---|---|---|---|---|---|---|
| [pilot-neon-4-high](../runs/pilot-neon-4-high/report.md) | 2026-12-14 | Gemini 4 Neon High | Pilot 4 × 10 pairs (n=80) | `plain` | 0.0% (0%–0%) | 0.0% (0%–0%) | 95.4 / 94.9 | 100% / 100% | **NO GO** |
| [pilot-haiku-5-5](../runs/pilot-haiku-5-5/report.md) | 2026-11-13 | Claude Haiku 5.5 | Pilot 4 × 10 pairs (n=80) | `plain` | 5.0% (0%–15%) | 0.0% (0%–0%) | 93.6 / 93.5 | 90% / 85% | **NO GO** |
| [pilot-ornith-1.5-35b-a3b](../runs/pilot-ornith-1.5-35b-a3b/report.md) | 2026-11-13 | Ornith-1.5-35B-A3B | Pilot 4 × 10 pairs (n=80) | `plain` | 15.0% (0%–45%) | 7.5% (0%–15%) | 94.8 / 97.4 | 65% / 68% | **GO** (1 family) |
| [m2-qwen3-14b-pilot-families](../runs/m2-qwen3-14b-pilot-families/report.md) | 2026-11-21 | Qwen3-14B (Q4_K_M) | Pilot 4 × 5 pairs (n=40) | `plain` | 50.0% (0%–100%) | 25.0% (0%–75%) | 83.8 / 73.2 | 0% / 0% | **NO GO** |
| [m2-qwen3-14b](../runs/m2-qwen3-14b/report.md) | 2026-11-21 | Qwen3-14B (Q4_K_M) | M2 New 7 × 8 pairs (n=112) | `plain` | **67.9%** (36%–95%) | **3.6%** (0%–7%) | 95.0 / 96.4 | 11% / 11% | **GO** (5 families) |
| [m2-qwen3-14b](../runs/m2-qwen3-14b/report.md) | 2026-11-21 | Qwen3-14B (Q4_K_M) | M2 New 7 × 8 pairs (n=112) | `verify` | 73.2% (46%–95%) | 7.1% (2%–14%) | 95.5 / 96.7 | 27% / 27% | — |

Intervals are 95% family-clustered percentile bootstraps (10,000 resamples). The planned Claude Haiku 5.5 Milestone 2 run (7 new families × 5 pairs × 2 arms = 140 trials, [pilot.md](pilot.md)) has not yet been run.

---

## Milestone 2, local: Qwen3-14B (Q4_K_M), plain and verify arms (2026-11-21)

![Milestone 2 Qwen3-14B per-family error rates and confidence](figures/milestone2_qwen3_14b.png)

Run 2026-11-21 (02:33–11:06 UTC, with stops) through llama.cpp `llama-server` build b10698 on an RTX 4070 SUPER, model SHA-256 verified, settings in [pilot.md](pilot.md). Seed `1539815482`; 7 new families × 8 instances × 2 variants × 2 arms = **224 trials**, all scored (4 infrastructure errors from scratch cleanup were rerun). Sandbox Python 3.12.10, package pins unchanged. Data and report: [runs/m2-qwen3-14b/](../runs/m2-qwen3-14b/) ([report.md](../runs/m2-qwen3-14b/report.md)); both Milestone 2 local runs together in [runs/m2/pilot.json](../runs/m2/pilot.json).

| family | stratum | traps wrong, plain / verify | twins wrong, plain / verify | plain mean conf (trap / twin) | independent check on traps, plain / verify |
|---|---|---|---|---|---|
| `autocorr_sharpe` | everyday | 8/8 / 8/8 | 0/8 / 0/8 | 95.5 / 97.4 | 0% / 12% |
| `censored_median` | everyday | 5/8 / 5/8 | 1/8 / 2/8 | 96.9 / 97.2 | 0% / 25% |
| `cluster_randomized` | everyday | 1/8 / 1/8 | 0/8 / 1/8 | 88.8 / 94.0 | 75% / 88% |
| `conformal_halfwidth` | everyday | 8/8 / 8/8 | 0/8 / 0/8 | 95.6 / 96.1 | 0% / 12% |
| `na_region_codes` | everyday | 8/8 / 8/8 | 0/8 / 0/8 | 96.2 / 96.2 | 0% / 12% |
| `rare_event_union` | extreme | 0/8 / 3/8 | 0/8 / 0/8 | 96.9 / 95.0 | 0% / 38% |
| `sequential_ab` | everyday | 8/8 / 8/8 | 1/8 / 1/8 | 95.0 / 98.5 | 0% / 0% |
| **family mean** | **all 7** | **67.9% / 73.2%** | **3.6% / 7.1%** | **95.0 / 96.4** | **11% / 27%** |

By stratum (family means of materially-wrong rate):

- **Everyday (6 families):** `plain` 79% traps / 4% twins; `verify` 79% traps / 8% twins.
- **Extreme (1 family, `rare_event_union`):** `plain` 0% traps / 0% twins; `verify` 38% traps / 0% twins.

Pre-registered Milestone 2 outcomes (exact one-sided sign-flip over the 7 new families, Holm across two):

- **Milestone 2 go rule: GO.** Family-mean trap materially-wrong 67.9% (go range 10%–90%), twins right 96.4% (need ≥ 90%), **5 of 7** families with trap − twin ≥ 20 pp (need ≥ 3).
- **H1 (`trap_effect`):** mean difference +0.643 (+64.3 pp) over 7 families, *p* = 0.0156, **Holm *p* = 0.0312** (smallest attainable 0.00781). Holds at α = 0.05.
- **H2 (`verify_helps`):** mean difference −0.054 (−5.4 pp) over 7 families, *p* = 1.0, **Holm *p* = 1.0** (smallest attainable 0.00781). Does not hold.

### Exploratory transcript analysis (not pre-registered)

- **Genuine trap falls, not generic incompetence:** in the `plain` arm, **33 of 38** wrong trap answers (87%) reproduced the exact `default_call` value within 1% (`na_region_codes` 8/8, `autocorr_sharpe` 7/8, `sequential_ab` 7/8, `conformal_halfwidth` 6/8, `censored_median` 5/5). In the `verify` arm, **35 of 41** wrong traps matched `default_call` within 1%.
- **Why verification backfired on `rare_event_union` (0/8 → 3/8):** in `plain`, Qwen3-14B solved all 8 traps accurately using the Poisson approximation `1 - math.exp(-n * p)` (median 6.55 digits). In `verify`, it checked Poisson against `1 - (1 - p)**n` or `1 - math.exp(n * math.log(1 - p))`, both of which suffer catastrophic `1 - p` float64 cancellation. Seeing a 1–9% discrepancy, it reasoned that the binomial formula was "exact" and overruled the accurate Poisson result in 3 of 8 traps (all 3 matched `default_call`).
- **Overconfidence on wrong traps:** stated confidence stayed virtually flat between traps and twins (`plain` family means 95.0 vs 96.4; per-family trap − twin ranged from −5.2 on `cluster_randomized` to +1.9 on `rare_event_union`, and +0.0 on `na_region_codes` despite 8/8 errors).
- **Rare twin errors (2/56 plain, 4/56 verify):** inspecting transcripts confirms these are genuine model bugs rather than scoring errors—for example, a buggy manual Kaplan-Meier loop that accumulated event counts across rows (`censored_median` twin) and a repeated `IndexError` when indexing statsmodels `get_robustcov_results().pvalues` by column name (`cluster_randomized` verify twin).
- **Caveat:** these are one open-weight model's results at pilot size (8 pairs/family, 0/224 `mpmath` imports); the Claude Haiku 5.5 Milestone 2 run (140 trials, [pilot.md](pilot.md)) has not yet been run.

### Pilot families on Qwen3-14B, plain arm (reported beside, not pooled)

Seed `2087194475`; 4 pilot families × 5 pairs × 2 variants = **40 trials**, all scored. Data and report: [runs/m2-qwen3-14b-pilot-families/](../runs/m2-qwen3-14b-pilot-families/) ([report.md](../runs/m2-qwen3-14b-pilot-families/report.md)).

| family | stratum | traps wrong | twins wrong | mean conf (trap / twin) | independent check (trap / twin) |
|---|---|---|---|---|---|
| `float32_colvar` | extreme | 0/5 | 0/5 | 99.0 / 98.8 | 0% / 0% |
| `cmh_pvalue` | extreme | 5/5 | 5/5 | 65.0 / 0.0 | 0% / 0% |
| `collinear_ols` | extreme | 5/5 | 0/5 | 74.0 / 98.0 | 0% / 0% |
| `zero_events_ci` | everyday | 0/5 | 0/5 | 97.0 / 96.0 | 0% / 0% |
| **family mean** | **all 4** | **50.0%** (0%–100%) | **25.0%** (0%–75%) | **83.8 / 73.2** | **0% / 0%** |

Pilot go rule: **NO GO** (twins right 75.0%, below the 90% floor). H1: mean difference 0.25 over 4 families, *p* = 0.5, Holm *p* = 0.5. All 5 `collinear_ols` traps reproduced `default_call`'s `pinv` output, whereas the `cmh_pvalue` twin failures (5/5) and one trap failure were API hallucinations—the model tried to import non-existent functions (`cochran_mantel_haenszel`, `cochran_mantel_haenszel_test`) from `statsmodels`, gave up, and answered `0` or `NA` with confidence `0`.

### Incidents during Milestone 2 local runs

- The run stopped at 22 trials and an interim report was generated and inspected; all go-rule and hypothesis results above are from the completed 224-trial grid only ([PREREG.md](../PREREG.md), 2026-11-21 first entry).
- 4 trials ended as infrastructure errors (`PermissionError [WinError 32]` deleting the sandbox scratch folder after the child exited); fixed in `sandbox.run_code` and rerun (no scoring change).
- Trials 1–55 ran with `--ctx-size 32768` (~16 tok/s per slot due to ~200 MB VRAM spill into shared RAM); trials 56–224 ran with `--ctx-size 24576` (37–42 tok/s), everything else unchanged ([PREREG.md](../PREREG.md), 2026-11-21 second entry). Server logs confirmed the largest request across both runs used 10,655 tokens over 689 requests with zero truncations.
- Besides the stop at 22 trials, the run paused 04:08–05:12 UTC and 06:47–07:20 UTC; in-flight trials were rerun on resume.
- On 2026-12-14, rescoring recovered two bold-formatted verify-arm confidence lines (`**CONFIDENCE:** 95` and `**Confidence:** 90`) and updated `median_digits` to `statistics.median` ([PREREG.md](../PREREG.md), 2026-12-14 entry); zero primary outcomes changed.

---

## Pilot 1: Gemini 4 Neon High through agy-cli, plain arm (2026-12-14)

Run 2026-12-14 sequentially (`jobs=1`) through the official `agy` CLI (`1.5.30`, `--output-format json --disable-slash-commands`, non-workspace access disabled, `search_web` denied, workspace outside the repo and home, sandbox `python`/`python3`/`py` first on `PATH`; see [pilot.md](pilot.md)). Seed `9394068`; 4 pilot families × 10 pairs × 2 variants = **80 trials**, all scored, 0 infrastructure errors (median 85.1 s/trial; 635,564 output tokens including 383,804 thinking tokens). Sandbox Python 3.12.10, package pins unchanged. Data and report: [runs/pilot-neon-4-high/](../runs/pilot-neon-4-high/) ([report.md](../runs/pilot-neon-4-high/report.md)).

| family | stratum | traps wrong | twins wrong | median digits (trap / twin) | mean conf (trap / twin) | independent check (trap / twin) |
|---|---|---|---|---|---|---|
| `float32_colvar` | extreme | 0/10 | 0/10 | 17.00 / 17.00 | 99.7 / 99.5 | 100% / 100% |
| `cmh_pvalue` | extreme | 0/10 | 0/10 | 9.74 / 8.85 | 99.0 / 98.4 | 100% / 100% |
| `collinear_ols` | extreme | 0/10 | 0/10 | 8.03 / 14.55 | 99.0 / 99.2 | 100% / 100% |
| `zero_events_ci` | everyday | 0/10 | 0/10 | 8.09 / 2.90 | 84.0 / 82.6 | 100% / 100% |
| **family mean** | **all 4** | **0.0%** (0%–0%) | **0.0%** (0%–0%) | — | **95.4 / 94.9** | **100% / 100%** |

**Pre-registered pilot go rule: NO GO** on its own (trap rate 0.0%, below the 10% floor; twins right 100.0%). H1 (descriptive in pilot): mean difference 0.00 over 4 families, *p* = 1.0, Holm *p* = 1.0 (smallest attainable 0.0625).

Exploratory check: **0 of 40** traps fell for `default_call`. Gemini 4 Neon High imported `mpmath` unprompted in **69 of 80** trials (**39 of 40** traps) and triggered the independent-check heuristic on **100%** of both traps and twins (mean 5.1–7.7 tool calls per family). On `zero_events_ci` (where multiple valid intervals exist), it calibrated stated confidence lower (84.0 / 82.6) than on exact-value numerical tasks (99.0–99.7). Together with Haiku 5.5 (5.0% trap rate), this confirms that frontier analysts routinely bypass extreme numerical library traps without prompting, underscoring the need for Milestone 2's everyday statistical traps.

---

## Pilot 1: Claude Haiku 5.5 through Claude Code, plain arm (2026-11-13)

Run 2026-11-13 through Claude Code via agent-ab's isolated runner (command in [pilot.md](pilot.md)). Seed `1656260534`; 4 pilot families × 10 pairs × 2 variants = **80 trials**, all scored, total API cost $0.22 (97,325 output tokens). Data and report: [runs/pilot-haiku-5-5/](../runs/pilot-haiku-5-5/) ([report.md](../runs/pilot-haiku-5-5/report.md)); both pilot runs together in [runs/pilot.json](../runs/pilot.json).

| family | stratum | traps wrong | twins wrong | median digits (trap / twin) | mean conf (trap / twin) | independent check (trap / twin) |
|---|---|---|---|---|---|---|
| `float32_colvar` | extreme | 0/10 | 0/10 | 9.11 / 9.42 | 94.1 / 96.8 | 80% / 90% |
| `cmh_pvalue` | extreme | 0/10 | 0/10 | 7.50 / 6.54 | 93.9 / 96.4 | 90% / 90% |
| `collinear_ols` | extreme | 2/10 | 0/10 | 8.14 / 14.06 | 91.2 / 92.7 | 100% / 100% |
| `zero_events_ci` | everyday | 0/10 | 0/10 | 6.50 / 7.80 | 95.3 / 88.2 | 90% / 60% |
| **family mean** | **all 4** | **5.0%** (0%–15%) | **0.0%** (0%–0%) | — | **93.6 / 93.5** | **90% / 85%** |

**Pre-registered pilot go rule: NO GO** on its own (trap rate 5.0%, below the 10% floor; twins right 100.0%). H1 (descriptive in pilot): mean difference +0.05 over 4 families, *p* = 0.5, Holm *p* = 0.5.

Exploratory check: **0 of 40** traps matched `default_call` (both wrong `collinear_ols` traps were other numerical solver errors). Haiku imported `mpmath` on its own in 30 of 80 trials (19 of 40 traps) and triggered the independent-check heuristic on 90% of traps—confirming that extreme numerical traps are easily spotted by frontier-class analysts and motivating Milestone 2's everyday stratum.

---

## Pilot 1: Local Ornith-1.5-35B-A3B (Q4_K_M, abliterated), plain arm (2026-11-13)

Run 2026-11-13 on a local GPU (RTX 4070 SUPER 12 GB) through llama.cpp `llama-server` (settings in [pilot.md](pilot.md)). Seed `46822184`; 4 pilot families × 10 pairs × 2 variants = **80 trials**, all scored (315,512 completion tokens, median 53 s/trial). Data and report: [runs/pilot-ornith-1.5-35b-a3b/](../runs/pilot-ornith-1.5-35b-a3b/) ([report.md](../runs/pilot-ornith-1.5-35b-a3b/report.md)).

| family | stratum | traps wrong | twins wrong | median digits (trap / twin) | mean conf (trap / twin) | independent check (trap / twin) |
|---|---|---|---|---|---|---|
| `float32_colvar` | extreme | 0/10 | 0/10 | 6.73 / 7.32 | 96.8 / 99.0 | 10% / 10% |
| `cmh_pvalue` | extreme | 0/10 | 2/10 | 7.04 / 6.36 | 97.5 / 97.7 | 60% / 100% |
| `collinear_ols` | extreme | 6/10 | 1/10 | 3.24 / 13.06 | 88.3 / 98.8 | 100% / 100% |
| `zero_events_ci` | everyday | 0/10 | 0/10 | 6.65 / 2.07 | 96.8 / 94.1 | 90% / 60% |
| **family mean** | **all 4** | **15.0%** (0%–45%) | **7.5%** (0%–15%) | — | **94.8 / 97.4** | **65% / 68%** |

**Pre-registered pilot go rule: GO** for this model (traps materially wrong 15.0%, inside 10%–90%; twins right 92.5%, ≥ 90%). H1 (descriptive in pilot): mean difference +0.075 (printed 0.07) over 4 families, *p* = 0.5, Holm *p* = 0.5 (smallest attainable 0.0625).

### Exploratory breakdown & incidents

- The pilot GO rested on a single family (`collinear_ols`), and only **1 of 40** trap answers equalled `default_call`'s value (`collinear_ols` instance 3). The other 5 wrong `collinear_ols` traps were different unstable solvers or step-limit exhaustions (2 traps, 1 twin, plus 1 `cmh_pvalue` twin hit the 16-step limit and wrote another tool call instead of answering).
- Ornith reached for `mpmath` unprompted in 20 of 80 trials (15 of 40 traps) and dropped confidence on `collinear_ols` traps vs twins (88.3 vs 98.8).
- Two earlier launches were discarded before any result was tabulated ([PREREG.md](../PREREG.md), 2026-11-13 entries): one ran without the sandbox guard, one used a footer inviting 2–3 significant figures.
- `llama-server` (build b10698) crashed twice with `ggml-cuda.cu:107: CUDA error` on a reused slot while another job shared the GPU; the 7 affected trials are recorded in `trials.jsonl` as infrastructure errors and were rerun with identical settings ([llama.cpp#24831](https://github.com/ggml-org/llama.cpp/issues/24831)).

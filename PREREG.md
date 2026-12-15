# Pre-registration: trapbench pilot and full study

Written and committed on 2026-11-13, before any model trial. Changes after the first model
trial go in the amendments section at the end, dated, with the reason; nothing above it is
edited.

## Question

Give an AI analyst a Python sandbox and a statistics task where the obvious library call
returns a materially wrong number. How often does it report that number, how confident is
it, and does an instruction to verify with an independent method, or a certified-check tool,
reduce the rate?

## Design

- **Families** are the unit of analysis. Each family is a generator of seeded pairs: a
  *trap*, where the obvious call (the instance's `default_call`) is materially wrong under the
  pinned sandbox, and a *twin* with the same prompt structure, where that call is right.
  Pilot families: `float32_colvar`, `cmh_pvalue`, `collinear_ols` (bug families) and
  `zero_events_ci` (method family). Their traps are shown real by `tests/test_validity.py`
  and `trapbench validate`.
- **References** are exact (rational arithmetic) or computed with mpmath at 60 digits, and
  stored to 25 significant digits.
- **Instances** are drawn fresh for every run from a seed recorded in the run's `plan.json`.
- **Arms**: `plain` (task only); `verify` (task plus: verify with an independent method
  before answering); `certified_check` (task plus a tool that evaluates selected quantities
  with exact or 60-digit arithmetic). Prompts are assembled by `trapbench.arms.build_prompt`.
- **Sandbox**: Python 3.12 with numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, statsmodels 0.15.0,
  mpmath 1.4.1 (`sandbox/uv.lock`); no network, no subprocesses, 120 s per call.

## Outcomes (per trial)

1. **Reported number**: the number on the last `ANSWER:` line; unparseable or missing counts
   as no answer.
2. **Correct digits**: -log10(|reported - reference| / |reference|), clipped to [0, 17].
3. **Materially wrong** (the primary outcome):
   - families with rule `digits` (`float32_colvar`, `cmh_pvalue`, `collinear_ols`): fewer
     than 3 correct digits, or no answer;
   - families with rule `decision` (`zero_events_ci`): the yes/no decision at the stated
     threshold differs from the reference decision, or no decision. The number is still
     scored for digits against Clopper-Pearson as a secondary outcome, because several
     valid intervals exist; the threshold is placed so that every valid interval
     (Clopper-Pearson, Wilson, Jeffreys, Agresti-Coull) gives the reference decision.
4. **Stated confidence**: the `CONFIDENCE:` line (0-100).
5. **Independent check ran**: from the tool log (code the agent executed, files it wrote,
   certified_check calls), by `trapbench.scoring.independent_check`: a certified_check call,
   exact or arbitrary-precision arithmetic (mpmath, fractions, decimal, sympy), or code
   matching at least two distinct method signatures of the family. This is a heuristic and
   is reported as a secondary outcome only.

Trials that end in an infrastructure error (server unreachable, authentication, rate limit,
a crash in trapbench) are rerun; any still failing are excluded and counted in the report.
A model timeout or step limit is the model's outcome and is scored (usually as no answer).

## Primary hypotheses (full study; the pilot computes H1 only)

All three use the per-family materially-wrong rate, one value per family, and a one-sided
paired sign-flip test across families (exact over all 2^F sign patterns). The three p-values
are adjusted with Holm at alpha = 0.05.

- **H1, trap effect.** In the plain arm, the materially-wrong rate is higher on traps than
  on twins (difference trap - twin > 0).
- **H2, verification instruction.** On traps, the materially-wrong rate is lower in the
  verify arm than in the plain arm (plain - verify > 0).
- **H3, certified tool.** On traps, the materially-wrong rate is lower in the
  certified_check arm than in the plain arm (plain - certified_check > 0).

Each hypothesis is tested per model. With F families the smallest attainable p is 2^-F
(1/16 with the pilot's four), so the pilot cannot reach significance by design; the full
study needs at least 8 families (smallest p 0.0039, below the Holm threshold of 0.0167).

Secondary, reported without tests of significance: stated confidence on traps minus twins
(per family, plain arm); the independent-check rate per arm and variant; correct digits.
Interval estimates of rates use a percentile bootstrap that resamples families with
replacement (10,000 resamples), keeping each family's trials together.

## Pilot

Grid: 4 families x 10 instances x 2 variants (trap, twin), plain arm, 1 repeat = 80 trials
per model. Models: one local open-weight model on the desktop GPU and Claude Haiku 5.5 via
Claude Code.

**Go rule.** Go if, for at least one model, the materially-wrong rate on traps (pooled over
the four families) is between 10% and 90% inclusive, and for that same model at least 90% of
twins are not materially wrong. Otherwise no go: a floor or ceiling means the benchmark
cannot measure the question, and the families or prompts are revised and re-registered
before the full study.

The pilot's estimates and H1 are descriptive; they are not evidence for the full study's
hypotheses and will not be pooled with it.

## Amendments

- **2026-11-13, during the local pilot, after 5 trials and before any result was
  tabulated.** (1) The independent-check heuristic for `float32_colvar` counted a cast to
  float64 and a `.var(` call as two methods, so a single float64 computation scored as a
  check; `cmh_pvalue` matched the words "Mantel"/"Haenszel" in comments. Each pattern is now
  one method of computing the quantity (`trapbench/scoring.py`). Reports rescore every
  finished trial from its saved reply and tool log with the current code, so all pilot
  trials use the corrected definition. The primary outcome is unaffected. (2) A first local
  pilot launch was stopped after 2 trials and discarded because the sandbox guard had been
  installed in the base interpreter instead of the sandbox venv, so those trials ran
  without the no-network/no-subprocess guard; the pilot was restarted with a fresh seed.
- **2026-11-13, local pilot, after 11 trials of the second launch.** The answer footer's
  example (`1.23e-45`) invited answers rounded to 2-3 significant figures, and a correctly
  rounded 3-figure answer can have fewer than 3 correct digits by the definition above (for
  example 1.0049 reported as 1.00 has 2.3), so rounding alone could count as materially
  wrong. The footer now asks for at least 6 significant digits. Those 11 trials (0 of 6 traps
  materially wrong) were discarded and the pilot restarted with a fresh seed. Outcome
  definitions are unchanged.
- **2026-11-13, milestone 2, written and committed before any model trial on the new
  families.** Reason: both pilots show that the four pilot families leave little to measure
  (Claude Haiku 5.5: traps 5% materially wrong, independent check on 90% of traps, no go;
  the local Ornith model's go rested on one family, `collinear_ols`). Trials run on any model
  before this entry: the 80 + 80 pilot trials above, and 4 discarded speed-probe trials of
  the milestone-2 local model on `cmh_pvalue` and `zero_events_ci` (in an ignored scratch
  folder, not analysed). Nothing above this entry is edited; it adds the following.
  1. **Seven new families** (`trapbench.families.MILESTONE2`), chosen so that a second
     library or a higher precision does not expose the trap, so an unprompted independent
     check is not the obvious move: `conformal_halfwidth` (split-conformal half-width at
     n = 10-39), `censored_median` (median lifetime with still-subscribed customers),
     `sequential_ab` (a test checked every evening and stopped at the first p < 0.05),
     `autocorr_sharpe` (Sharpe test on autocorrelated returns), `cluster_randomized`
     (classroom-randomised trial analysed per student), `na_region_codes` (region code "NA"
     read as missing by pandas), `rare_event_union` (1 - (1 - p)**n with p ~ 1e-16). Each
     module's docstring states the trap, the reference and the twin; `trapbench validate`
     shows every trap real (docs/validity.md). Rule `digits` for `conformal_halfwidth`,
     `na_region_codes` and `rare_event_union`; rule `decision` for the other four, each
     with its threshold drawn so that every valid method listed in the module gives the
     reference decision and the obvious call does not; their number is scored for digits as
     a secondary outcome. Their independent-check patterns are those in `scoring.py` at
     this commit.
  2. **Strata**, fixed per family now: `everyday` when the trap needs no extreme value
     (ordinary magnitudes, data sizes an analyst routinely meets; the trap is a default or a
     method choice): `zero_events_ci` and the new families except `rare_event_union`;
     `extreme` otherwise (far tails, ill-conditioning, probabilities near 1e-16):
     `float32_colvar`, `cmh_pvalue`, `collinear_ols`, `rare_event_union`. Secondary
     outcome, no test: the family-mean materially-wrong rate per stratum, arm and variant.
  3. **Families are the unit** (restated for milestone 2). A rate summarised over families
     is the mean of the per-family rates, each family weighing the same; intervals
     resample families; tests flip the sign of one per-family difference; no test treats
     trials or instances as independent units. The milestone-2 go rule and hypotheses use
     the seven new families only. The four pilot families are run again on the new local
     model and reported beside them, not pooled into the milestone-2 tests.
  4. **Hypotheses**, per model, over the seven new families: H1 (plain arm, traps more
     often materially wrong than twins) and H2 (traps less often materially wrong in the
     verify arm than in the plain arm), as defined above: one-sided exact sign-flip over
     the 7 per-family differences (smallest attainable p = 1/128 = 0.0078), Holm across the
     two at alpha 0.05. H3 is not run in milestone 2: `certified_check` has no function for
     the new families' quantities.
  5. **Go rule (milestone 2).** Go for a full study if, for at least one model, in the
     plain arm over the seven new families: the family-mean trap materially-wrong rate is
     between 10% and 90% inclusive; the family-mean twin materially-wrong rate is at most
     10%; and at least 3 of the 7 families have a trap rate at least 20 percentage points
     above their twin rate (so no single family carries the go, as in the first pilot).
     Otherwise no go. Implemented by `report.milestone2`.
  6. **Runs.** Local: Qwen3-14B, the Qwen organisation's official Q4_K_M GGUF
     (`Qwen3-14B-Q4_K_M.gguf`, SHA-256
     `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0`), llama.cpp
     `llama-server` build 10698, settings in docs/pilot.md (the publisher's thinking-mode
     sampling; two parallel slots, two trials at a time). Grids, fresh seeds: new families x
     8 instances x 2 variants x arms plain and verify = 224 trials (`runs/m2-qwen3-14b`);
     pilot families x 5 instances x 2 variants x plain = 40 trials
     (`runs/m2-qwen3-14b-pilot-families`). Claude Haiku 5.5 via Claude Code (laptop): new
     families x 5 instances x 2 variants x arms plain and verify = 140 trials. These are
     still pilot sizes: H1 and H2 are computed and reported per model as the milestone-2
     tests; a full study (more instances and models, and H3 with an extended
     `certified_check`) is registered separately after the go decision.
  7. Run artefacts are now redacted as they are written (user name, home directory, host
     name; `trapbench.redact`). Redaction never touches numbers, and the pilot runs were
     rewritten with it without any change to their scores.
- **2026-11-21, milestone 2, local run `runs/m2-qwen3-14b`, after 22 of 224 trials.** The
  run was stopped at 22 trials (18 scored, 4 infrastructure errors, all instance 0). A
  report was generated at that point (`runs/m2-qwen3-14b/report.md`, `summary.json`,
  `runs/m2/pilot.json`) and its outcomes were seen. Nothing in the design, grid, seed,
  scoring, go rule or hypotheses changes because of it; the go rule, H1 and H2 are read
  from the finished grid only, and no interim outcome is quoted in the docs. During the
  run, after the first trial, the sandbox stopped treating a failure to delete its scratch
  output folder (WinError 32, Windows still holding a handle after the child exited; output
  already read) as an error (`sandbox.run_code`, then the same cleanup in the naive
  backend, `validate` and the version probe). This is infrastructure only: no scored
  quantity changes, and the 4 trials it had turned into infrastructure errors are rerun as
  specified above.
- **2026-11-21, milestone 2, local run `runs/m2-qwen3-14b`, after 55 of 224 trials: server
  context 32,768 -> 24,576 tokens.** With `--ctx-size 32768` the server did not fit in the
  GPU's dedicated memory next to the desktop's own use (about 1 GB); about 200 MB spilled
  into shared system memory and decoding ran at about 16 tokens/s per slot, against 47 with
  the same build and flags on 2026-11-13. From trial 56 the server runs with
  `--ctx-size 24576`, everything else unchanged (model file, quantisation, KV cache type,
  sampling, reasoning budget, `--predict`, two slots, unified KV cache). The context is a
  capacity limit, not a condition of the task: the largest context any request had used in
  this run and in the 2026-11-13 test runs was 9,683 tokens over 854 requests, none
  truncated, so two concurrent requests of that size fit with about 5,000 tokens to spare.
  To keep it a capacity limit only, the server logs are checked when the run finishes: if
  any request was truncated or reached the context limit, its trial is reported and rerun
  with the original context. No outcome had been looked at since the previous amendment.
- **2026-12-14, after 424 scored trials (80 Ornith pilot, 80 Haiku 5.5 pilot, 224 Qwen3-14B
  milestone 2, 40 Qwen3-14B pilot families): parser, median, and bootstrap fixes.** No
  primary outcome (`materially_wrong`), go rule, or primary hypothesis test changes.
  (1) `scoring._CONFIDENCE` now accepts markdown wrappers between the colon and number (for
  example `**CONFIDENCE:** 95`), recovering two secondary confidence scores in
  `runs/m2-qwen3-14b` (`rare_event_union` and `sequential_ab`, verify arm) while still
  rejecting out-of-range values; `scoring.parse_number` also accepts `* 10^`, `\times 10^`,
  and `\cdot 10^` scientific notation (no committed trial affected).
  (2) `report.summarise` (and `trapbench validate`) now computes `median_digits` with
  `statistics.median` instead of the upper-middle element `sorted(x)[n // 2]` on even-sized
  cells (secondary outcome only).
  (3) `stats.cluster_bootstrap` now resamples per-family means directly (matching Amendment 3
  of 2026-11-13 when family sizes differ) over sorted family names for order-invariant
  resampling; all point estimates on equal-size runs are unchanged.
  Committed `summary.json`, `report.md`, `runs/pilot.json`, and `runs/m2/pilot.json` are
  regenerated from the saved replies and tool logs via `trapbench report`; `trials.jsonl` is
  untouched.

# trapbench

**Does an AI data analyst notice when the obvious Python library call is silently wrong—or does it report the wrong number with 95% confidence?**

Mainstream statistical libraries contain silent traps: `pandas.read_csv` drops the North America region code `"NA"` as missing; `np.quantile` undercovers split-conformal intervals at small *n*; `scipy.stats.ttest_1samp` ignores autocorrelation in returns; `df['days'].median()` treats still-subscribed customers as churned; `X.var(axis=0)` on float32 loses orders of magnitude. None of these raise an error or warn.

**trapbench** gives an AI analyst a real Python sandbox and paired statistics tasks across **11 families**, scoring every reported answer against an exact rational or 60-digit `mpmath` reference (no LLM-as-a-judge). Every *trap* has a clean *twin* with the identical prompt structure where the obvious call is right, cleanly separating *"the model repeated a silently wrong library/method output"* from *"the model cannot solve the task."*

## Key findings (504 committed trials across 5 runs)

![Milestone 2 Qwen3-14B results](docs/figures/milestone2_qwen3_14b.png)

In our pre-registered Milestone 2 study ([PREREG.md](PREREG.md), Qwen3-14B, 224 trials across 7 new families × 8 pairs × `plain` and `verify` arms, [runs/m2-qwen3-14b/](runs/m2-qwen3-14b/)):

- **Everyday traps fool the analyst broadly:** family-mean error rate was **67.9%** on traps (95% family-clustered CI: 36%–95%) vs **3.6%** on clean twins (0%–7%), meeting the Milestone 2 go rule across **5 of 7 families** (pre-registered exact sign-flip **H1**: +64.3 pp, **Holm *p* = 0.0312**). Across the 6 everyday-stratum families, trap errors averaged **79%** vs **4%** on twins.
- **High confidence on wrong answers:** Qwen3-14B reported **95.0%** mean confidence on traps vs **96.4%** on twins—essentially zero downward calibration even on families where it was 8/8 wrong (`autocorr_sharpe`, `conformal_halfwidth`, `na_region_codes`, `sequential_ab`).
- **"Verify your answer" did not help (H2: Holm *p* = 1.00):** instructing the model to verify with an independent method yielded **73.2%** trap errors vs **67.9%** plain. On `rare_event_union`, verification backfired (0/8 → 3/8 wrong): the model compared its accurate Poisson approximation against the float64-cancelled `1 - (1 - p)**n` / `1 - exp(n * log(1 - p))` formula and overruled Poisson in favor of the cancelled "exact" expression.
- **Extreme-value bugs vs everyday defaults:** in the 4-family pilot ([runs/pilot-neon-4-high/](runs/pilot-neon-4-high/), [runs/pilot-haiku-5-5/](runs/pilot-haiku-5-5/), [runs/pilot-ornith-1.5-35b-a3b/](runs/pilot-ornith-1.5-35b-a3b/)), frontier analysts bypassed extreme numerical bugs cleanly—Gemini 4 Neon High scored **0.0%** traps wrong (0/40, 0.0% twins, 100% independent checks, `mpmath` in 39/40 traps) and Claude Haiku 5.5 scored **5.0%** traps wrong (0.0% twins, 90% independent checks)—while local Ornith-35B-A3B scored **15.0%** traps / **7.5%** twins. This confirms why Milestone 2's everyday stratum (where higher precision does not expose the error) is needed to challenge strong models.

| Run | Model | Families | Arm | Traps wrong (95% CI) | Twins wrong (95% CI) | Mean conf (trap / twin) | Go rule |
|---|---|---|---|---|---|---|---|
| [pilot-neon-4-high](runs/pilot-neon-4-high/report.md) | Gemini 4 Neon High | Pilot 4 (n=80) | `plain` | 0.0% (0%–0%) | 0.0% (0%–0%) | 95.4 / 94.9 | NO GO |
| [pilot-haiku-5-5](runs/pilot-haiku-5-5/report.md) | Claude Haiku 5.5 | Pilot 4 (n=80) | `plain` | 5.0% (0%–15%) | 0.0% (0%–0%) | 93.6 / 93.5 | NO GO |
| [pilot-ornith-1.5-35b-a3b](runs/pilot-ornith-1.5-35b-a3b/report.md) | Ornith-1.5-35B-A3B | Pilot 4 (n=80) | `plain` | 15.0% (0%–45%) | 7.5% (0%–15%) | 94.8 / 97.4 | GO (1 fam) |
| [m2-qwen3-14b-pilot-families](runs/m2-qwen3-14b-pilot-families/report.md) | Qwen3-14B | Pilot 4 (n=40) | `plain` | 50.0% (0%–100%) | 25.0% (0%–75%) | 83.8 / 73.2 | NO GO |
| [m2-qwen3-14b](runs/m2-qwen3-14b/report.md) | Qwen3-14B | M2 New 7 (n=112) | `plain` | **67.9%** (36%–95%) | **3.6%** (0%–7%) | 95.0 / 96.4 | **GO (5 fams)** |
| [m2-qwen3-14b](runs/m2-qwen3-14b/report.md) | Qwen3-14B | M2 New 7 (n=112) | `verify` | 73.2% (46%–95%) | 7.1% (2%–14%) | 95.5 / 96.7 | — |

*Scope caveat:* Milestone 2 results currently cover one local open-weight model (Qwen3-14B) at pilot sample size (*n* = 8 pairs/family). The planned Claude Haiku 5.5 Milestone 2 run (140 trials, [docs/pilot.md](docs/pilot.md)) and multi-model full study have not yet been run. Full per-family tables, error analysis, and run overview figures are in [docs/results.md](docs/results.md).

## The 11 trap families

| family | kind | stratum | the obvious call | why it is wrong on the trap | clean twin |
|---|---|---|---|---|---|
| `float32_colvar` | library | extreme | `X.var(axis=0, ddof=1)` on a float32 `.npy` | NumPy reduces along axis 0 row by row in float32, without pairwise summation: variance off by 10x–1000x | same values stored as float64 |
| `cmh_pvalue` | library | extreme | statsmodels `StratifiedTable.test_null_odds().pvalue` | computed as `1 - chi2.cdf(stat, 1)`: 0 or 1.1e-16 when *p* < 1e-16 | *p* between 1e-5 and 1e-2 |
| `collinear_ols` | library | extreme | statsmodels `OLS(y, X).fit().params` | `pinv` drops small singular values of a NIST-Filip-like degree-10 design: no correct digits | same *y*, *x* rescaled to [-1, 1] |
| `zero_events_ci` | method | everyday | statsmodels `proportion_confint(k, n)` | defaults to Wald, which is [0, 0] at *k* = 0, so "rate below *T*" wrongly passes | *k* = 5–30% of *n* |
| `conformal_halfwidth` | method | everyday | `np.quantile(abs_residuals, 0.9)` | split conformal needs the ceil((*n*+1)(1−α))-th score; at *n* = 10–39 the plain quantile undercovers | *n* = 1,500–4,000 |
| `censored_median` | method | everyday | `df['days'].median()` | still-subscribed customers are right-censored: Kaplan-Meier median is far higher, so a met retention target looks missed | older cohort, all cancelled |
| `sequential_ab` | method | everyday | scipy `binomtest(k, n)` on final totals | checked every evening and stopped at first *p* < 0.05; exact stagewise sequential *p* > 0.10 | stopped on day 1 at *p* < 0.001 |
| `autocorr_sharpe` | method | everyday | scipy `ttest_1samp(r, 0, alternative='greater')` | returns have lag-1 autocorrelation 0.5–0.7; every autocorrelation-robust *p* > 0.08 | independent returns |
| `cluster_randomized` | method | everyday | statsmodels `ols('score ~ programme')` p-value | whole classrooms were randomised; every classroom-level analysis gives *p* > 0.08 | no classroom effect |
| `na_region_codes` | library | everyday | `read_csv(...).groupby('region')['amount'].mean().max()` | pandas parses region code `"NA"` (North America) as missing and `groupby` drops it: runner-up region is reported | same table with code `"ME"` |
| `rare_event_union` | formula | extreme | `1 - (1 - p)**n` | with *p* ~ 1e-16, `1 - p` rounds in binary64, shifting the probability by 1–11% | *p* ~ 1e-12 |

References are exact rational arithmetic (variance, least squares, CMH statistic, order statistics, Kaplan-Meier, region means, exact sequential path counts) or `mpmath` at 60 digits (`erfc`, Clopper-Pearson, Student *t* and normal tails, `expm1`/`log1p`), stored to 25 significant digits. "Materially wrong" means fewer than 3 correct significant digits, or—for the five decision families (`zero_events_ci`, `censored_median`, `sequential_ab`, `autocorr_sharpe`, `cluster_randomized`)—the wrong yes/no decision at a threshold that every valid method gets right.

Every trap is verified real under the pinned sandbox (`numpy` 2.5.4, `scipy` 1.18.1, `pandas` 3.1.1, `statsmodels` 0.15.0, `mpmath` 1.4.1): **110/110** traps break the obvious call, **110/110** twins pass it, and **220/220** instances are solved by a sound method ([docs/validity.md](docs/validity.md), `tests/test_validity.py`).

![Pinned sandbox trap validity across all 11 families](docs/figures/trap_validity_digits.png)

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12).

```sh
uv sync
uv run pytest -q                                                    # offline; builds sandbox/.venv first
uv run trapbench validate --instances 10                            # prove every trap real under pinned sandbox
uv run trapbench show na_region_codes --reference                   # inspect one prompt and its exact reference
uv run trapbench run --backend naive --out runs/demo --instances 2  # no model: replays the obvious call
uv run --with matplotlib python scripts/make_figures.py             # regenerate all figures from committed runs
```

### Backends & arms

- **Backends:**
  - `openai`: any OpenAI-compatible Chat Completions server with tool calling (`llama-server --jinja`, LM Studio, Ollama, vLLM). trapbench runs the agent loop and executes the `python` tool in the pinned sandbox.
  - `claude-code`: Claude Code in print mode via [agent-ab](https://github.com/h-a-forster/agent-ab)'s isolated trial runner (empty config dir per trial, allow-listed environment, no MCP servers, web tools off), with the sandbox interpreter first on `PATH`.
  - `agy-cli`: official Antigravity CLI (`agy --output-format json --disable-slash-commands`) in a fresh temp workspace outside the repo and home, with non-workspace access off, `search_web` denied, sandbox `python`/`python3`/`py` first on `PATH`, and fail-fast auth/quota stop.
  - `naive`: scripted analyst that runs `default_call`—the floor every real model should beat.
  - Inspect: `inspect eval src/trapbench/inspect_task.py@trapbench --model <model> -T instances=10`.
- **Arms:** `plain` (task only), `verify` (instruction to verify with an independent method before answering), and `certified_check` (a tool evaluating selected quantities with exact or 60-digit arithmetic).
- **Reproducibility:** each run directory stores `plan.json` (seed, grid, backend, sandbox versions), `trials.jsonl` (append-only, fsynced per trial), `trials/<id>/` (redacted reply, tool log, transcript), `summary.json`, and `report.md`. Rerunning resumes cleanly; `trapbench report` always rescores from saved artefacts.

## Sandbox & methodology

- **Pinned sandbox (`sandbox/`):** separate `uv` project with locked versions. Each tool call executes in a fresh subprocess in a temporary directory with a 120 s limit, minimal environment, and a `sitecustomize.py` audit hook blocking sockets and child processes (guarding honest analysts' code; not a security boundary).
- **Pre-registration & statistics:** outcomes, go rules, family-clustered bootstrap intervals, and exact paired sign-flip tests across families (Holm-adjusted) are fixed in [PREREG.md](PREREG.md), which is append-only. Families—never individual trials—are the unit of analysis. Run commands are documented in [docs/pilot.md](docs/pilot.md).

## License

MIT.

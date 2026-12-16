# Running the pilot

The pilot grid (PREREG.md): 4 families x 10 instances x 2 variants (trap, twin), plain arm,
1 repeat = 80 trials per model. `trapbench run` appends each finished trial to
`runs/<name>/trials.jsonl` and skips finished trials when rerun with the same command, so a
crash or a stop loses at most the trial in flight. A fresh seed is drawn on the first run and
recorded in `plan.json`; reruns reuse it.

## Gemini 4 Neon High through agy-cli

Uses the official `agy` CLI (`--output-format json --disable-slash-commands`) in a fresh temporary workspace outside the repository and home directory, with non-workspace access disabled, `search_web` denied, and the pinned sandbox Python first on `PATH` (including `python3` and `py` shims). Always run sequentially (`--jobs 1`):

```powershell
uv run trapbench run --backend agy-cli --model gemini-4-neon-high --out runs/pilot-neon-4-high --families float32_colvar,cmh_pvalue,collinear_ols,zero_events_ci --instances 10 --arms plain --jobs 1
uv run trapbench report runs/pilot-neon-4-high
```

Any auth, quota, or rate-limit failure latches a fatal stop on the backend so `trapbench run` exits immediately without retrying.

## Claude Haiku 5.5 through Claude Code

Needs Claude Code on PATH and a credential in the environment: agent-ab's isolation gives
every trial an empty config directory, so the saved login is not used.
`claude setup-token` prints a long-lived `CLAUDE_CODE_OAUTH_TOKEN`. Expected cost: about
$0.015 per trial, so about $1.20 for the 80 (each trial is capped at $0.50).

PowerShell, from the repository root:

```powershell
uv sync
uv run trapbench sandbox          # builds sandbox/.venv and prints the pinned versions
$env:CLAUDE_CODE_OAUTH_TOKEN = "<token from claude setup-token>"
for ($i = 1; $i -le 4; $i++) {
  uv run trapbench run --backend claude-code --model claude-haiku-5-5 --out runs/pilot-haiku-5-5 --instances 10 --arms plain --max-budget-usd 0.5
  if ($LASTEXITCODE -eq 0) { break }
}
uv run trapbench report runs/pilot-haiku-5-5 runs/pilot-ornith-1.5-35b-a3b --out runs
```

`trapbench run` exits 1 while any trial still has an infrastructure error (auth, rate limit,
CLI crash); the loop reruns only those. Workspaces go outside the home directory
(`C:\agent-ab-workspaces` on Windows), and the run refuses to start if a `CLAUDE.md`,
`AGENTS.md` or `.claude/` instruction file sits in any parent of that folder.

## Local open-weight model (GPU)

The local pilot used llama.cpp's `llama-server` (build 10698, commit 742347b2e) with
`Huihui-Ornith-1.5-35B-A3B-abliterated.Q4_K_M.gguf` (a 35B mixture-of-experts model with 3B
active parameters, 4-bit; expert layers partly in system RAM), started as:

```
llama-server --model Huihui-Ornith-1.5-35B-A3B-abliterated.Q4_K_M.gguf
  --alias ornith-1.5-35b-a3b-abliterated-q4km --n-gpu-layers 99 --n-cpu-moe 26
  --ctx-size 32768 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on
  --reasoning-budget 8192 --reasoning-format deepseek --temp 0.6 --top-p 0.95 --top-k 20
  --min-p 0 --presence-penalty 0 --repeat-penalty 1 --parallel 1 --cache-ram 0
  --predict 16384 --threads 8 --jinja --host 127.0.0.1 --port 8091
```

Sampling is the model publisher's general-use setting, set on the server, so trapbench sends
none. Then:

```
uv run trapbench run --backend openai --model ornith-1.5-35b-a3b-abliterated-q4km \
  --base-url http://127.0.0.1:8091/v1 --out runs/pilot-ornith-1.5-35b-a3b --instances 10
```

Any OpenAI-compatible server with tool calls works the same way (LM Studio, Ollama's `/v1`,
vLLM); pass `--sampling '{"temperature": 0.6}'` when the server does not set it.

## Milestone 2 (PREREG.md amendment of 2026-11-13)

The seven new families, plain and verify arms. Families are listed explicitly so that a run
directory's grid never changes when families are added later.

### Claude Haiku 5.5: 140 trials

7 families x 5 instances x 2 variants x 2 arms. Expected cost about $2-4 at the first
pilot's rate (the new tasks may take a few more turns); each trial is capped at $0.50.

```powershell
uv sync
uv run trapbench sandbox
$env:CLAUDE_CODE_OAUTH_TOKEN = "<token from claude setup-token>"
$fams = "conformal_halfwidth,censored_median,sequential_ab,autocorr_sharpe,cluster_randomized,na_region_codes,rare_event_union"
for ($i = 1; $i -le 4; $i++) {
  uv run trapbench run --backend claude-code --model claude-haiku-5-5 --out runs/m2-haiku-5-5 --families $fams --instances 5 --arms plain,verify --max-budget-usd 0.5
  if ($LASTEXITCODE -eq 0) { break }
}
uv run trapbench report runs/m2-haiku-5-5 runs/m2-qwen3-14b runs/m2-qwen3-14b-pilot-families --out runs/m2
```

The report prints each run's milestone-2 go rule and H1/H2; `runs/m2/pilot.json` holds all three runs.

### Local: Qwen3-14B (GPU)

Model: `Qwen3-14B-Q4_K_M.gguf` from the Qwen organisation's own repository
(huggingface.co/Qwen/Qwen3-14B-GGUF), SHA-256
`500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0`, 9,001,752,960 bytes,
cached outside the repository. Served by llama.cpp `llama-server` build 10698 (commit
742347b2e), fully on the GPU (RTX 4070 SUPER 12 GB), two parallel slots sharing a 24k
context, the publisher's thinking-mode sampling:

```
llama-server --model Qwen3-14B-Q4_K_M.gguf --alias qwen3-14b-q4km --n-gpu-layers 99
  --ctx-size 24576 --kv-unified --parallel 2 --cache-type-k q8_0 --cache-type-v q8_0
  --flash-attn on --reasoning-budget 8192 --reasoning-format deepseek --temp 0.6
  --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1 --cache-ram 0
  --predict 16384 --threads 8 --jinja --host 127.0.0.1 --port 8093
```

The first 55 trials of `runs/m2-qwen3-14b` ran with `--ctx-size 32768`. On a 12 GB card
whose desktop holds about 1 GB of VRAM, that context does not fit in dedicated memory
(8.6 GiB weights + ~2.7 GiB `q8_0` KV cache + ~0.8–1.0 GiB CUDA/compute buffers):
Windows WDDM places the excess in shared system memory over PCIe and decoding drops from
about 47 to 16 tokens/s per slot. In `runs/m2-qwen3-14b/trials.jsonl`, wall-clock output
throughput per slot rose from 18.45 tok/s median (p10 13.58, p90 23.13; median trial
270.8 s) across scored trials 1–55 to 39.67 tok/s median (p10 37.23, p90 41.51; median
trial 127.2 s, a 2.15x speedup) across trials 56–224 at `--ctx-size 24576` (~680 MiB less
KV cache), and 41.47 tok/s median (p90 44.07) in `runs/m2-qwen3-14b-pilot-families`. The
largest context any request had used was 9,683 tokens (none truncated), so 24,576 tokens
hold two such requests at once; see the PREREG amendment of 2026-11-21 (second entry). For
future 12 GB local runs, verify with `nvidia-smi` after server startup that dedicated VRAM
is not saturated (newer `llama-server` builds also support `--fit on` to prevent silent
shared-memory spill).

Then, each wrapped in the same retry loop as above:

```
uv run trapbench run --backend openai --model qwen3-14b-q4km --base-url http://127.0.0.1:8093/v1 \
  --out runs/m2-qwen3-14b --families <the seven above> --instances 8 --arms plain,verify --jobs 2
uv run trapbench run --backend openai --model qwen3-14b-q4km --base-url http://127.0.0.1:8093/v1 \
  --out runs/m2-qwen3-14b-pilot-families --families float32_colvar,cmh_pvalue,collinear_ols,zero_events_ci \
  --instances 5 --arms plain --jobs 2
```

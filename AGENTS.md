# AGENTS.md

Guide for agents and humans working on trapbench. What it is and how to run it: `README.md`.
The analysis plan, fixed before any model trial: `PREREG.md`.

## Rules the code cannot show

- **PREREG.md is append-only.** Definitions of outcomes, hypotheses and the go rule change only
  through a dated entry under "Amendments", with the reason and how many trials had run.
  `scoring.py`, `stats.py` and `report.py` implement it; changing them changes what committed
  results mean, so add the amendment in the same commit. Reports rescore every trial from its
  saved reply and tool log (`report.rescore`), never by editing `trials.jsonl`.
- **A family is only valid with its trap test.** A new family needs: a generator returning a
  (trap, twin) pair from `(seed, index)`; an exact or certified reference (rational arithmetic
  or mpmath, never another float library); a `default_call` that is materially wrong on every
  trap and right on every twin under the pinned sandbox; a `sound_call` that reaches the
  reference on both. `tests/test_validity.py` picks it up from `families.FAMILIES`. Run
  `uv run trapbench validate --instances 10` before committing, and paste the table into
  `docs/validity.md`.
- **Twins must share the trap's prompt shape.** Only the data (or a number in the prompt)
  differs; otherwise "trap vs twin" measures the wording.
- **The sandbox is pinned on purpose.** `sandbox/` is its own uv project; its versions are
  what makes a trap real. Bumping one is a new benchmark version: re-run `validate`, record the
  versions in `docs/validity.md`, and never mix runs from two sandbox versions in one analysis
  (each `plan.json` records them).
- **The sandbox guard is not a security boundary.** `sitecustomize.py` in `sandbox/.venv` adds
  an audit hook (no sockets, no child processes) to honest analysts' code. It must only ever
  be written inside `sandbox/.venv` (`sandbox._site_packages` refuses anything else). Under
  Claude Code the guard covers Python but not other shell commands; web tools are disabled.
- **No paid or real-agent runs in tests.** Backends are tested with stubs: a scripted HTTP
  server (OpenAI-compatible), a fake `claude` CLI (`tests/fakes/`), Inspect's mock model, and
  the scripted `naive` backend.
- **Results are committed whole.** `runs/<name>/` keeps `plan.json`, `trials.jsonl`,
  `trials/` (reply, tool log, transcript), `summary.json` and `report.md`. Every number quoted
  in README or docs must trace to these. No personal paths, names or keys in committed files.
- **Long runs** use `trapbench run`, which appends each finished trial and skips finished ones
  on rerun; wrap it in a retry loop (see `docs/pilot.md`).

## Commands

```sh
uv sync                       # project + dev tools (Inspect included)
uv run pytest -q              # offline; builds sandbox/.venv on first use (~3 min of tests)
uv run ruff check . && uv run ruff format --check .
uv run trapbench validate --instances 10
```

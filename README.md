# holo-optimise

Agent-driven ML research harness to push the accuracy / cost Pareto frontier of H Company's open Holo3.1 models on GUI grounding.

## How agents are supervised (Antigravity)

Three independent layers of enforcement sharing one source of truth ([loop/guard.py](loop/guard.py)):

1. **Research loop (Antigravity Python SDK)**: `loop/orchestrator.py` runs each role (director, implementer, critic, scout, analyst) as a separate SDK agent.
   - **Tools:** no shell (`run_command` is never visible); only `scout` has web access; tests run through one custom tool restricted to `tests/strategies` or `tests/train`.
   - **Policies:** deny by default (`loop/policies.py`). Hidden test splits (`data/splits/test/*`) and `.env` are unreadable; writes are confined to each role's directories.
   - **Budget:** hard cap on model calls per role + hard USD cap (`infra/budget.py`, default `$200`).
   - **Gates:** deterministic Python checks (typed spec, scope, frozen arbiter integrity, unit tests, critic verdict) before anything reaches the arbiter.
2. **Interactive sessions (Antigravity hooks)**: `.agents/hooks.json` guards every `agy` / App session opened in this repo.
3. **CI (GitHub Actions)**: `.github/workflows/ci.yml` runs unit tests, frozen arbiter integrity, and `exp/*` branch scope checks.

## Layout
- `program.md`: research objective, fidelity ladder and hard rules.
- `agents/`: role prompts (`director`, `scout`, `implementer`, `critic`, `analyst`).
- `harness/`: frozen evaluation arbiter (`data.py`, `metrics.py`, `models.py`, `eval.py`).
- `strategies/`: inference strategies editable by agents (`base.py`, `baseline.py`, `zoom.py`).
- `analysis/`: Error Atlas (`atlas.py`).
- `infra/`: hard GPU budget ledger (`budget.py`, `budget.json`).
- `loop/`: guard, policies, schemas, orchestrator, experiment runner.
- `research/`: versioned research memory (`insights.md`, `dead_ends.md`).
- `runs/`: gitignored runtime state (evals, specs, leaderboard, journal).

## Quickstart
```sh
uv sync --extra inference
.venv/bin/python -m pytest -q

# Prepare ScreenSpot-v2 dev_search / dev_confirm splits (grouped by image, SHA-256 verified)
.venv/bin/python -m harness.data --prepare dev --verify

# Run Holo-3.1-0.8B baseline on 10 examples (Apple Silicon MPS / CUDA / CPU)
.venv/bin/python -m harness.eval \
  --model Hcompany/Holo-3.1-0.8B \
  --strategy strategies.baseline:BaselineStrategy \
  --split dev_search --limit 10 --run-id baseline_10

# Generate Error Atlas
.venv/bin/python -m analysis.atlas runs/evals/baseline_10/predictions.jsonl

# Freeze the arbiter once official baselines are reproduced
.venv/bin/python -m loop.guard freeze

# Run one autonomous research cycle
GEMINI_API_KEY=... .venv/bin/python -m loop.orchestrator --cycles 1
```

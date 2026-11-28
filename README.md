# holo-optimise

Agent-driven ML research harness to push the accuracy / cost frontier of H Company's open Holo
models on GUI grounding.

## How agents are supervised (Antigravity)

Three independent layers of enforcement:

1. **Research loop (Antigravity Python SDK)**: `loop/orchestrator.py` runs each role (director,
   implementer, critic, then scout and analyst) as a separate SDK agent.
   - **Tools:** no shell. `run_command` is never visible, only the scout has web access, and
     tests run through a single custom tool restricted to `tests/strategies` or `tests/train`.
   - **Policies:** deny by default. Reads of the hidden test split and secrets are denied, and
     writes outside the role's directories are denied (`loop/policies.py`).
   - **Budget:** a hard cap on model calls per role.
   - **Gates between roles:** deterministic Python. A typed spec, a scope check, unit tests and a
     critic verdict come before anything reaches the arbiter.
2. **Interactive sessions (Antigravity hooks)**: `.agents/hooks.json` guards every `agy` or App
   session opened in this repo. No reads of hidden paths, no force push, and no edits to the
   arbiter once `harness/FROZEN` exists.
3. **CI (GitHub Actions)**: runs the unit tests and the frozen arbiter integrity check, and fails
   any `exp/*` branch that leaves the experiment scope.

All three layers share one source of truth: `loop/guard.py`.

## Layout
- `program.md`: research objective and hard rules.
- `agents/`: role prompts.
- `loop/`: guard, policies, schemas, orchestrator, experiment runner.
- `research/`: insights, dead ends and hypothesis cards (research memory, versioned).
- `runs/`: runtime journal, specs and leaderboard (not versioned).
- `harness/`: frozen evaluator (lot 2, not built yet).
- `strategies/`, `train/`: the only code directories agents may edit (lot 2+).

## Run
```sh
uv sync
uv run pytest -q
GEMINI_API_KEY=... uv run python -m loop.orchestrator --cycles 1
```
Freeze the arbiter after reproducing the official scores: `uv run python -m loop.guard freeze`.

## Status
Supervision layer in place and unit-tested. The arbiter does not exist yet, so experiments stop
at the `pending` evaluation stage. No live agent run has been done yet (no API key configured).

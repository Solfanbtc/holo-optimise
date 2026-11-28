# holo-optimise

Agent-driven ML research harness to push the accuracy / cost frontier of H Company's open Holo
models on GUI grounding.

## Layout
- `program.md`: research objective and hard rules.
- `agents/`: role prompts (director, scout, implementer, critic, analyst) run with `gemini -p`.
- `research/`: insights, dead ends and hypothesis cards (research memory).
- `harness/`: frozen evaluator (to come).
- `strategies/`, `train/`: the only directories agents may edit (to come).
- `loop/`, `infra/`: orchestrator and budget-capped GPU runner (to come).

## Status
Lot 0: scaffold. Nothing has been measured yet.

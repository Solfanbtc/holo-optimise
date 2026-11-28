# Research program: Holo optimization

## Objective
Push the accuracy / cost Pareto front of H Company's open Holo models on GUI grounding.
Headline hypothesis (unvalidated): an optimized Holo3.1-0.8B reaches Holo3.1-4B accuracy on
ScreenSpot-Pro at a fraction of the compute.

## Hard rules (enforced by the orchestrator, never negotiable)
1. Never read, modify or evaluate on the `test` split. Only Paul triggers test evaluations.
2. Never modify `harness/`, `data/`, `loop/`, `infra/` or this file. Editable: `strategies/`, `train/`.
3. Every experiment states a one-sentence hypothesis and a numeric prediction before running.
4. An experiment is kept only if it extends the Pareto front beyond the paired-bootstrap noise
   on `dev-search`, then survives re-validation on `dev-confirm`.
5. Respect the budget ledger. The orchestrator refuses runs that would exceed the cap.
6. Log everything, including failures, to `research/`. Check `research/dead_ends.md` first.

## Splits
- `dev-search`: visible to agents, used for every experiment.
- `dev-confirm`: used only to re-validate winners (guards against false positives).
- `test`: ScreenSpot-Pro and OSWorld-G full sets. Hidden from agents.

## Fidelity ladder
1. 100 examples, 0.8B
2. 300 examples
3. full `dev-search`
4. 3 seeds
5. `dev-confirm`

Promote an idea only if it survives the current rung.

## Research directions (initial priors, to be refined by the director)
- Inference-time: two-pass zoom, multi-sample voting, input resolution, visual token pruning.
- Training: GRPO with distance-shaped click reward, hard-example filtering, zoom self-distillation,
  teacher distillation from larger Holo models.
- Efficiency: quantization, prefix caching across steps, model cascades.
- Diagnosis: systematic error patterns (small icons, dense text, 4K, dark mode, coordinate bias).

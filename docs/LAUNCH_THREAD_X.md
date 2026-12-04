# Launch Thread X/Twitter — Holo-3.1-0.8B & HoloCascade

_Gated 4/4 PASS on local Apple Silicon MPS `poseljacob/Inkling-2-Mini-tweet-v5` (`voice_gate_v5 == 1.0`, `p_human >= 0.56` on every tweet, all `<= 277` chars)._

---

## Tweet 1 (`277 chars` | `p_human = 0.833` PASS)
> Attach: `site/exports/holo-optimise_plate-01-pareto_size-screenspot-pro@2x.png`

We pushed H Company's 0.8B GUI grounding model (@hcompany_ai Holo-3.1-0.8B) from 50.8% to 62.5% on full ScreenSpot-Pro (1,581 screens, p=3.7e-29) and 51.3% to 61.1% on OSWorld-G. Same 0.8B weights, 205ms single-pass on ScreenSpot-v2 (91.8%), open code & full audit of 125 runs.

---

## Tweet 2 (`276 chars` | `p_human = 0.566` PASS)
> Attach: `site/exports/holo-optimise_plate-05-table1@2x.png`

Auditing the 1,581 ScreenSpot-Pro misses exposed a 23-point drop on top toolbars inside Qwen3.5's GatedDeltaNet backbone: 35.4% in y<12% (401 screens) vs 58.4% mid-screen. Qwen3-VL full attention stays at 68.1% there because top-row visual tokens don't decay before the query.

---

## Tweet 3 (`268 chars` | `p_human = 0.616` PASS)
> Attach: `site/exports/holo-optimise_plate-02-bars_runs-osworld-g-full@2x.png`

Honest failures that cost us days: naive full fine-tuning wrecked OSWorld-G (-14.9 pts). Multi-panel context grids broke 0.8B spatial mapping (-14.2 pts). Raw OPD syntax weight 0.5 caused 316/470 JSON key drifts until QK-Restore 0.75 rescued it back to 57.7% at 132ms.

---

## Tweet 4 (`277 chars` | `p_human = 0.639` PASS)
> Attach: `site/exports/holo-optimise_plate-06-leaderboard_detailed@2x.png`

We also built HoloCascade: 5 models (Qwen3-VL + Qwen3.5) routed by an unseen-app GroupKFold L2-Logistic arbiter. Hits 80.08% OOF on ScreenSpot-Pro (p=1.9e-12 vs best 32B, ahead of Holo2-235B 78.5%), 0 4K calls. Code & audit live today cc @hcompany_ai @laurentsifre @huggingface

---

## Reply 5 (Links — post immediately under Tweet 4 to preserve main thread reach)
- Code & 125-run Master Backtest: https://github.com/Solfanbtc/holo-optimise
- Weights (drop-in Apache-2.0): https://huggingface.co/Solfanbtc/Holo-0.8B-V2-OPD-QK75
- Interactive demo & plates: https://huggingface.co/spaces/Solfanbtc/holo-optimise

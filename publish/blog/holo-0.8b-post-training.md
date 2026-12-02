# Post-training a 0.8B GUI grounding model for professional screens

*What moved ScreenSpot-Pro from 50.79 to 61.80 with a single 0.8B model, what did not, and where the result sits among public models.*

All numbers below are generated from the raw `report.json` and `predictions.jsonl` of each run by
`analysis/build_publications.py`. Scores from other teams are quoted from their own reports and were not re-run.

## Summary

- **ScreenSpot-Pro (all 1,581 items).** Base Holo3.1-0.8B: 50.79 in our harness.
  Post-trained checkpoint with Zoom Consistency: **61.80** (+11.01 pts, +246/−72 items, McNemar p = 2.1e-23), 3.05 model calls per click on average.
  A router over two 0.8B runs reaches 62.49.
- **OSWorld-G (bbox subset, n = 470).** 51.28 → **57.66 in one pass** (132 ms median on A100), 60.85 with re-grounding (271 ms, A100), 61.06 with Zoom Consistency.
- **Zoom Consistency is a usable confidence signal.** When the model agrees with itself across zoom levels (zc ≥ 0.85), accuracy is 69.5 % on 82.0 % of screens; below, 26.7 % on the other 18.0 %.
- **Where it sits.** Added to the public ScreenSpot-Pro leaderboard (100 entries, commit `b0f829d`), the single model would rank 41 of 101 and the router 40 of 101. Small models with zoom-in score higher: HuzzleWorld-2B (Zoom In) (70.84), HuzzleWorld-1B (Zoom In) (63.50), MAI-UI-2B (Zoom In) (62.81). This is not the best small model on that board.

![Table 1](../../site/exports/holo-optimise_plate-05-table1@2x.png)

## Setup

**Model.** `Hcompany/Holo-3.1-0.8B` (Qwen3.5 architecture, apache-2.0). The model returns a JSON click `{"x", "y"}` in a 0–1000 frame normalised to the screenshot.

**Benchmarks.**

| Split | Items | Role |
|---|---:|---|
| ScreenSpot-Pro, full test | 1,581 | headline, same items as the official benchmark |
| ScreenSpot-Pro, seed-42 sample | 200 | fast screening during development |
| OSWorld-G, bbox items only | 470 | second benchmark; polygon and refusal items dropped by the loader |
| ScreenSpot-v2, dev-confirm | 379 | held-out dev subset, not the official 1,272 items |

Split files are frozen and hashed (`data/splits/manifest.json`), training pools are de-duplicated against every evaluation image by SHA-256. Every comparison against the base model is paired on the same items and tested with an exact McNemar test (`n01` items fixed, `n10` items broken).

**Hardware.** Runs were executed on NVIDIA A100 and L4 GPUs. Latencies are only ever compared within one GPU type; router latencies are sums of runs measured on different GPUs and are not reported as wall-clock numbers.

## Training: on-policy distillation, then QK-Restore

1. **V2-OPD.** On-policy distillation from `Hcompany/Holo4-27B` (same tokenizer as the student): the 0.8B student generates its own click, the teacher scores that trajectory with a reverse KL weighted by coordinate digit position (GUI-SD, 10:3:1 on hundreds:tens:ones), plus a hidden-state cosine alignment through a projector that is dropped at export. LoRA targets attention, Gated DeltaNet, MLP and the vision PatchMerger; the ViT blocks are not LoRA targets.
2. **QK-Restore 0.75.** The merged delta is re-applied to the base with the Q and K projection deltas scaled by 0.25, which keeps the base model's attention routing on 4K screenshots while retaining most of the distilled behaviour.

One pass, no zoom: seed-42 SS-Pro 55.50 → 59.50; OSWorld-G 51.28 → 57.66 (+46/−16, p = 1.8e-04); ScreenSpot-v2 dev-confirm 88.92 → 91.82 (p = 0.043).

## Inference: look again, closer, and check agreement

- **Re-grounding arbiter.** Multi-scale passes are clustered and weighted by effective magnification; when clusters disagree, each candidate is re-asked as the model's own grounding task on a 384 px crop upscaled 1.5×, and the candidate that re-grounds near the crop centre wins. No Yes/No verification, which this model was never trained for.
- **Zoom Consistency + DiMo-GUI.** Coarse-to-fine passes (full view, then crops around the previous click). The score is `zc = max(0, 1 − 2·drift)`, with drift the distance between a pass's click and the previous crop centre, divided by the crop diagonal (Om Labs, 2026; DiMo-GUI, arXiv:2507.00008). It needs no training and no calibration.
- **Router.** Picks one run per item. `full_sspro_router_2spec_v2_base` scores candidates with zc, model confidence and cross-run agreement (weights 0.6 / 0.25 / 0.15); `full_sspro_zc_router_geom_only` uses zc alone. The oracle is the share of items solved by at least one source.

## Results

### ScreenSpot-Pro, all 1,581 items

| Run | Accuracy (%) | 95% CI | vs. base (pts, McNemar) | Calls / click | Median latency (GPU) |
|---|---:|---:|---:|---:|---:|
| Holo-3.1-0.8B (base, one pass) | 50.79 | [48.26, 53.26] | — | 1.0 | 1,866 ms (L4) |
| Holo-0.8B V2-OPD-27B QK75 (Reground) | 61.54 | [59.08, 64.07] | +10.75 (p = 2.9e-24) | 2.65 | 813 ms (A100) |
| Holo-0.8B V2-OPD-27B QK75 (ZC + DiMo) | 61.80 | [59.33, 64.20] | +11.01 (p = 2.1e-23) | 3.05 | 2,129 ms (L4) |
| Router 2x 0.8B (pure geometric ZC) | 62.37 | [59.96, 64.71] | +11.57 (p = 2.7e-28) | 6.1 | sum of sources, n/a |
| Router 2x 0.8B (V2-OPD + Base) | 62.49 | [60.09, 65.02] | +11.70 (p = 3.7e-29) | 5.03 | sum of sources, n/a |

Oracle of the router sources: 67.36 % for `full_sspro_router_2spec_v2_base`, 67.93 % for the geometric ZC router. Per-domain and per-type breakdowns are in plate 06 (Detailed view) of the Space.

![Bars](../../site/exports/holo-optimise_plate-02-bars_runs-screenspot-pro-full@2x.png)

### OSWorld-G, bbox subset (n = 470)

| Run | Accuracy (%) | 95% CI | vs. base (pts, McNemar) | Calls / click | Median latency (GPU) |
|---|---:|---:|---:|---:|---:|
| Holo-3.1-0.8B (base, one pass) | 51.28 | [46.81, 55.75] | — | 1.0 | 1,397 ms (L4) |
| Holo-0.8B V2-OPD-27B QK75 (one pass) | 57.66 | [52.77, 62.13] | +6.38 (p = 1.8e-04) | 1.0 | 132 ms (A100) |
| Holo-0.8B V2-OPD-27B QK75 (Reground) | 60.85 | [56.38, 65.11] | +9.57 (p = 2.5e-06) | 2.74 | 271 ms (A100) |
| Holo-0.8B V2-OPD-27B QK75 (ZC + DiMo) | 61.06 | [56.60, 65.32] | +9.79 (p = 5.9e-06) | 3.07 | 1,532 ms (L4) |

![Latency Pareto, A100 only](../../site/exports/holo-optimise_plate-01-pareto_lat-osworld-g-full-a100@2x.png)

### Seed-42 ScreenSpot-Pro sample (n = 200)

Used for screening. The best single 0.8B run with zoom reaches 67.50 against 70.50 for Holo-3.1-4B in one pass in the same harness; a three-way ZC router reaches 68.00 (oracle 74.00). A pair of recursive-zoom runs has an oracle of 76.00: the headroom is in choosing, not in generating.

## Zoom Consistency as calibration

Run `full_sspro_v2opd27_qk75_zc`, 1,581 items.

| zc | Items | Share (%) | Accuracy (%) |
|---|---:|---:|---:|
| < 0.50 | 107 | 6.8 | 24.3 |
| 0.50 - 0.70 | 84 | 5.3 | 27.4 |
| 0.70 - 0.85 | 94 | 5.9 | 28.7 |
| 0.85 - 0.95 | 270 | 17.1 | 48.5 |
| >= 0.95 | 1026 | 64.9 | 75.0 |

The gap between the two sides of the 0.85 threshold is 42.9 points. In a computer-use loop the low-zc fifth of screens is where an agent should ask, scroll or try another tool instead of clicking.

![Calibration and comparison](../../site/exports/holo-optimise_plate-03-parchment@2x.png)

## Where this sits among public models

![Pareto](../../site/exports/holo-optimise_plate-01-pareto_size-screenspot-pro@2x.png)

Reported scores, each from the authors' own harness:

| Model | Params | ScreenSpot-Pro | OSWorld-G | Source |
|---|---:|---:|---:|---|
| Holo3.1-0.8B | 0.8B | 54.3 | 57.5 | H Company, Holo3.1 blog, Figure 2 |
| Holo3.1-4B | 4B | 66.5 | 73.1 | H Company, Holo3.1 blog, Figure 2 |
| Holo3.1-9B | 9B | 69.1 | 75.7 | H Company, Holo3.1 blog, Figure 2 |
| Holo3.1-35B-A3B | 35B | 71.5 | 78.8 | H Company, Holo3.1 blog, Figure 2 |
| GUI-Owl-1.5-2B | 2B | 57.8 | 52.8 | GUI-Owl-1.5 report, arXiv:2602.16855, Tables 4, 5, 7 |
| GUI-Owl-1.5-4B | 4B | 66.8 | 63.7 | GUI-Owl-1.5 report, arXiv:2602.16855, Tables 4, 5, 7 |
| GUI-Owl-1.5-8B | 8B | 71.1 | 65.8 | GUI-Owl-1.5 report, arXiv:2602.16855, Tables 4, 5, 7 |
| GUI-Owl-1.5-32B | 32B | 72.9 | 66.8 | GUI-Owl-1.5 report, arXiv:2602.16855, Tables 4, 5, 7 |
| UI-Venus-2-9B | 9B | 73.0 | — | UI-Venus-2-9B model card |
| UI-Venus-1.5-2B | 2B | 57.7 | 59.4 | UI-Venus-1.5-2B model card, Table 1 |
| UI-Venus-1.5-8B | 8B | 68.4 | 69.7 | UI-Venus-1.5-2B model card, Table 1 |

Two caveats. First, harnesses differ: H Company reports 54.3 for Holo3.1-0.8B on ScreenSpot-Pro, our harness measures 50.79 for the same weights, so the cleanest comparison is ours against the base in our harness. Second, the 100-entry public leaderboard (`GUI-Agent/grounding-leaderboard`, commit `b0f829d`, 2026-12-02) places the single model at rank 41 and the router at rank 40; 3 entries that state 2B parameters or fewer score higher, all with zoom-in. Holo3.1-4B reports 66.5.

![Leaderboard neighbourhood](../../site/exports/holo-optimise_plate-06-leaderboard_neighbours@2x.png)

## What did not work

| Attempt | Benchmark | Δ (pts) | Cause | Status |
|---|---|---:|---|---|
| Zoom without upscale (TwoPassZoom) | SS-Pro (n=200) | -4.50 (+14/−23, p = 0.188) | A 20x20 px icon stays under 0.4 ViT token (32x32 px per token). | re-computed from runs |
| Dual-image [overview, crop] | SS-Pro (n=1581) | -14.23 (+104/−329, p = 2.8e-28) | Coordinate-frame confusion between the two images (never seen in pre-training). | re-computed from runs |
| Full-FT ViT on noisy ShowUI | OSWorld-G (n=470) | -14.89 (+21/−91, p = 1.4e-11) | Destroys the pre-trained ViT; LoRA on DeltaNet + PatchMerger protects vision. | re-computed from runs |
| Blind 4-quadrant scan without abstention | OSWorld-G (n=470) | -3.19 (+17/−32, p = 0.044) | Without an absent class the model self-confirms a distractor (zc = 0.99). | re-computed from runs |
| Zero-shot Yes/No binary arbiter | SS-Pro (n=200) | -3.00 | 0.8B is not calibrated on binary VQA; equal voting overrides pass 3. | documented, run not on Drive |
| Averaging two distant clicks (>0.5% diag) | SS-Pro (n=200) | -2.50 | The midpoint lands in the empty gap between two 16 px icons. | documented, run not on Drive |

## Limitations

- One harness, one prompt; external numbers are quoted, not re-run.
- OSWorld-G and ScreenSpot-v2 results are on subsets and are not comparable to official numbers.
- The router uses runs from two checkpoints, one of which is the base model with recursive zoom; it is a system result, not a model result.
- The checkpoint is distilled from a cc-by-nc-4.0 teacher; check the license before any commercial use.

## Reproduce

```bash
python3 analysis/build_benchmark_bundle.py      # raw runs -> site/data/benchmarks_bundle.json
python3 analysis/export_plates.py               # plates -> site/exports/*@2x.png
python3 analysis/build_publications.py          # this article, model card, Space, leaderboard PR
```

Weights: `Solfanbtc/Holo-0.8B-V2-OPD-QK75` (upload pending). Visual gallery of fixed and broken items: `site/gallery.html`.

## Add Holo-0.8B-V2-OPD-QK75 to ScreenSpot-Pro

Adds two entries to `results/screenspot_pro.json` (merge the objects of `screenspot_pro_entries.json`):

| Entry | Overall | Text | Icon | Avg. calls |
|---|---:|---:|---:|---:|
| Holo-0.8B-V2-OPD-QK75 (Zoom In) | 61.80 | 76.05 | 38.74 | 3.05 |
| Holo-0.8B Router (2 x 0.8B, Zoom In) | 62.49 | 76.15 | 40.40 | 5.03 |

- Model: https://huggingface.co/Solfanbtc/Holo-0.8B-V2-OPD-QK75
- Evaluation: all 1,581 ScreenSpot-Pro items, hit = click inside the ground-truth box, one frozen harness.
  Per-application and per-group values are computed from the per-item predictions.
- The base Holo3.1-0.8B scores 50.79 in this harness (H Company reports 54.3), so the
  improvement is measured against our own base number.
- The router entry combines two runs, one of which is the base model; it is listed as a system, like other cascades on the board.
- Expected positions against commit `b0f829d`: 41 and 40 of 101.

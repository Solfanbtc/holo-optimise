# holo-optimise

Pushing H Company's tiny **`Holo-3.1-0.8B`** (`< 1B` parameters, `~1.6 GB` in bf16) and **`Holo4-27B`** on high-resolution 4K GUI grounding through disciplined harness engineering, surgical post-training, and strict zero-leakage evaluation.

> **A quick note on intent.** I am not an academic researcher — I am an independent builder testing how far sub-1B open-weights GUI models can go on modest hardware (including an Apple M5 laptop and ~$150 of rented A100/H100 compute) when you treat evaluation, error analysis, and inference harnesses seriously. Every number below can be audited directly from raw `(pred_x, pred_y)` coordinates in [`proof/`](proof/) in under a second, every failed idea is listed alongside what worked, and everything I have not yet optimized is explicitly marked.

- **Fine-tuned 0.8B weights (`1.6 GB` bf16, Apache-2.0)**: [`Solfanbtc/Holo-3.1-0.8B-v1`](https://huggingface.co/Solfanbtc/Holo-3.1-0.8B-v1)
- **Zero-dependency 1,581-screen verifier**: `python3 proof/verify_scores.py`
- **Free Colab T4 1-click demo**: [`notebooks/try_holo_harness_colab.ipynb`](notebooks/try_holo_harness_colab.ipynb)

---

## 1. Headline Results (Independently Verifiable)

Run `python3 proof/verify_scores.py` (Python 3 stdlib only, zero `pip install`) to recompute every ScreenSpot-Pro hit directly from raw pixel coordinates and ground-truth bounding boxes across all `1,581` 4K screens.

| System | Benchmark | Accuracy | Exact Hits | 95% Wilson CI | Protocol / Notes |
|---|---|---:|---:|---|---|
| `Hcompany/Holo-3.1-0.8B` Base (our 1-pass harness) | ScreenSpot-Pro | `50.79%` | `803 / 1,581` | `[48.32%, 53.25%]` | Official weights, zero zoom |
| `Hcompany/Holo-3.1-0.8B` (H Co. published card) | ScreenSpot-Pro | `54.30%` | — | — | H Company Holo3.1 blog Fig. 2 |
| **Ours: Pure `0.8B` Self-Cascade (v1)** | **ScreenSpot-Pro** | **`63.57%`** | **`1,005 / 1,581`** | **`[61.16%, 65.90%]`** | **5-fold unseen-app OOF · `+12.78 pts` vs. base (`p = 4.19e-39`) · `#1` worldwide `<= 1B`** |
| `Hcompany/Holo3.1-4B` (5x larger target, H Co.) | ScreenSpot-Pro | `66.50%` | — | — | `76%` of the `0.8B -> 4B` gap closed (`2.93 pts` left) |
| **Ours: Pure `0.8B` (v1, 5-fold OOF)** | **OSWorld-G\*** | **`62.55%`** | **`294 / 470`** | — | `+11.27 pts` vs. base `51.28%` · single-pass `V4-Jedi-Soup` = `58.30%` |
| **Ours: `HoloCascade` (`Holo4-27B` + `Qwen3-VL`)** | **ScreenSpot-Pro** | **`85.71%`** | **`1,355 / 1,581`** | **`[83.89%, 87.34%]`** | **5-fold unseen-app OOF · `p = 6.72e-34` vs. solo `#1` 32B · Tied `#1` worldwide** |

*\*OSWorld-G note: our `n = 470` evaluates bbox items only; H Company's published `57.5%` (`0.8B`) and `73.1%` (`4B`) cover the full split.*

Untouched 1-pass transfer (`V3-Super 0.8B`, zero zoom, never optimized for these splits): **ScreenSpot-v2 `91.2%`** · **GroundUI-1K `83.3%`** · **WebClick `80.8%`**.

---

## 2. Verify Every Score in 2 Seconds

No GPU, no dataset download, no dependencies:

```bash
python3 proof/verify_scores.py
```

What this checks on all `1,581` ScreenSpot-Pro screens:
- Recomputes `hit = (x1 <= pred_x <= x2) and (y1 <= pred_y <= y2)` directly from raw pixel predictions in `proof/*.jsonl` and asserts zero discrepancy against stored flags.
- Verifies exact `1,581` unique IDs, 95% Wilson confidence intervals, and exact two-sided binomial McNemar `p`-value (`+234 wins / -32 regressions`, `7.3x` win/loss ratio).
- Reproduces the segment-by-segment audit (`CAD +22.22 pts`, `Micro <0.05% +14.85 pts`, `Icons +14.24 pts`, `Scientific +13.78 pts`, `Dev +13.04 pts`, `Text +11.87 pts`, `Office +10.00 pts`).
- Reproduces the spatial **GatedDeltaNet top-12% toolbar drop** directly from raw base `0.8B` coordinates.
- Verifies the exact pixel error of all 6 real 4K clips shown in the demo video (`Photoshop 2,769 px -> 0.2 px`, `AutoCAD 487 px -> 0.4 px`, `VS Code 2,166 px -> 1.7 px`, `DaVinci Resolve 1,715 px -> 1.7 px`, `Blender 1,150 px -> 6.5 px`, `Android Studio 1,494 px -> 3.0 px`).

---

## 3. Try the Zero-Retrain Harness on Your Own Screenshot in 30 Seconds

Half of the gain (`+8.3 pts` on 4K ScreenSpot-Pro) requires **zero fine-tuning** and runs directly on H Company's official public `Hcompany/Holo-3.1-0.8B` weights on a MacBook (Apple Silicon MPS) or free Colab T4 GPU:

### Local (Mac Apple Silicon / NVIDIA GPU)
```bash
pip install "transformers>=5.0.0" "accelerate>=1.4.0" pillow
PYTHONPATH=. python3 scripts/try_on_screenshot.py \
  --image path/to/your_screenshot.png \
  --prompt "add new layer" \
  --out base_vs_harness.png
```

### Free Google Colab T4 (1-Click Notebook)
Open [`notebooks/try_holo_harness_colab.ipynb`](notebooks/try_holo_harness_colab.ipynb), run all cells, and upload any desktop screenshot to compare Base `0.8B` (1-pass) vs. the Zero-Retrain Harness side-by-side.

### Python SDK / Drop-in HTTP Endpoint (for Agent S2 / OSWorld / MCP)
```python
from sdk.holo_grounder import HoloGrounder

grounder = HoloGrounder("Hcompany/Holo-3.1-0.8B", mode="fast_adaptive", soft_digit=True)
res = grounder.ground("screenshot.png", "Click the Export to PDF icon")
print(res.to_osworld_pyautogui())  # -> pyautogui.click(1420, 88)
```

---

## 4. Key Technical Findings & Honest Negative Ablations

### What worked (and why)
1. **Zero-Retrain Inference Harness (`50.8% -> 59.1%`, `+8.3 pts` with 0 training)**
   - **Fast-Adaptive Zoom (`~2.5` average passes)**: skips pass-2 cropping whenever pass-1 coordinate log-probability is already confident (`strategies/fast_adaptive.py`).
   - **Soft-Digit Expected-Value Decoding (`0 ms` extra compute)**: computes continuous expectation over coordinate digit logits instead of hard greedy argmax.
   - **Cyclic Top-Bar Roll (`deltanet-roll`)**: error analysis on ScreenSpot-Pro revealed a sharp spatial asymmetry in `Qwen3.5` hybrid **GatedDeltaNet** — accuracy drops **~23 points in the top 12% toolbar** (`~35%` vs. `~58%` mid-screen), whereas full-attention `Qwen3-VL` holds `68.1%` there. Cyclically rolling the top bar into mid-screen recovers top-toolbar targets without cropping away context.
2. **Surgical Post-Training (`59.1% -> 62.5%`, zero catastrophic forgetting)**
   - **On-Policy Distillation (OPD)** from same-family `Hcompany/Holo4-27B`.
   - **`QK-Restore 75%`**: restores 75% of base Q/K projection weights after fine-tuning to preserve attention geometry and stop JSON coordinate key drift.
   - **6-Domain Jedi + Top-Bar Roll Model Soup**: trained locally on Apple M5, pushing `OSWorld-G` single-pass from `51.3%` to **`58.30%`** (`61.49%` with `fast_adaptive`).
3. **Pure `0.8B` Self-Cascade (`62.5% -> 63.57%`, `#1 <= 1B`)**
   - Strict 5-fold unseen-app GroupKFold routing across 8 pure-`0.8B` views (zero `> 1B` models) cuts regressions vs. Base from `53` down to **`32`** (`+234 / -32`, `7.3x` win/loss ratio) and lifts `OSWorld-G` OOF to **`62.55%`**. Union oracle across the 8 pure-`0.8B` views is **`75.27%` (`1,190 / 1,581`)**.
4. **Cross-Family `HoloCascade` (`85.71%`, Tied `#1` Worldwide)**
   - Pairing `Hcompany/Holo4-27B` native 4K (`74.07%`, Qwen3.5) with Qwen3-VL specialists (`Indeed-UI-32B`, `KV-Ground-8B`, `GUI-Owl-32B`) under strict 5-fold unseen-app OOF exploits orthogonal cross-family errors (`+2.98 pts` over single-model `#1` 32B, `p = 6.72e-34`; every domain `> 82%`, Office `92.7%`).

### Rejected experiments (NOT included in my final model)
To avoid any ambiguity: none of the negative numbers below are regressions in my shipped model (`63.57%`, `+234 wins / -32 regressions`). They are ideas I tested during development and explicitly **discarded** because they hurt accuracy:
- **Naive full SFT (without `QK-Restore`)**: **`-14.9 pts`** (rejected — destroys GatedDeltaNet attention geometry and breaks structured coordinate keys; motivated `QK-Restore 75%`).
- **Pass-1 Toolbar Carving (`sspro200`)**: **`-7.5 pts`** (`66.0% -> 58.5%`, rejected — aggressive pass-1 cropping destroys global screen context).
- **Frozen-Backbone Dual-Head Override (`OSWorld-G`)**: **`-1.49 pts`** (`59.57% -> 58.09%`, `+8 / -15`, rejected — keeping the vision backbone frozen degrades grounding overrides).

---

## 4b. Speed, Memory Footprint & Cost per 1,000 Clicks (Measured)

Why a `< 1B` model matters in practice for local workflows and commoditized harnesses:
- **Memory footprint**: **`~1.6 GB`** in bf16 (`0.8B`) — **`5x` smaller** than `Holo3.1-4B` (`~8 GB`), **`40x` smaller** than `32B` models (`~64 GB`), and **`90x` smaller** than the `72B` models it outperforms (`~144 GB`, requiring 2x 80GB GPUs). Runs locally on an Apple Silicon laptop or free Colab T4.
- **Measured 1-pass latency & cost** (batched `eval_fast`, `$0.45/h` GPU baseline):
  - `WebClick` (`80.8%`): **`213 ms` / click** (`$0.027` per 1,000 actions — ~`37,000` clicks per `$1`)
  - `GroundUI-1K` (`83.3%`): **`237 ms` median** (`$0.053` per 1,000 actions)
  - `OSWorld-G` (`58.3%` 1-pass): **`309 ms` mean** (`$0.039` per 1,000 actions — ~`25,800` clicks per `$1`)
  - `ScreenSpot-v2` (`91.2%`): **`503 ms` mean** (`$0.063` per 1,000 actions)
  - `ScreenSpot-Pro 4K`: **`676 ms` median** 1-pass (`~132 ms` on A100), **`2.13 s` median** multi-pass zoom (`$0.37` per 1,000 4K clicks)
- **Harness speed levers**: `Fast-Adaptive Zoom` averages **`2.4–2.5` passes** (`1.8x` fewer passes than 4-quadrant zoom at `4.29` passes while gaining `+3.8 pts` on OSWorld-G), `Soft-Digit` adds **`0 ms`** overhead, and native NVIDIA `flash-linear-attention` + `causal-conv1d` kernels accelerate GatedDeltaNet up to **`~5x`** over fallback PyTorch SDPA.

---

## 5. What Is NOT Optimized Yet (Next: v2 `V5-ULTRA`)

To be completely upfront about current gaps:
- **Icons (`41.56%`) still trail Text (`77.18%`)**, and **Creative (`54.84%`)** / **`OSWorld-G` (`62.55%` vs. `4B 73.1%`)** still have clear headroom.
- **`Showdown`** and **multi-step live `OSWorld` VMs** have not been optimized yet.
- My v2 training pipeline (`V5-ULTRA` in `scripts/run_h100_v5_ultra.sh` & `scripts/run_colab_v5_ultra.sh`, 123 unit tests passing) is ready to run on dedicated A100/H100 compute: 60K zero-leakage icon-balanced corpus (`Jedi + UGround + AgentNet VM`) + cross-family consensus denoising + native **2-step Self-Zoom RLVR (`RLOO-GRPO`)** targeting `Holo3.1-4B` parity.

---

## 6. Repository Map

- `proof/` — Raw 1,581-screen prediction JSONLs + zero-dependency `verify_scores.py`
- `scripts/try_on_screenshot.py` — 30-second side-by-side CLI on your own screenshot
- `notebooks/try_holo_harness_colab.ipynb` — 1-click free Colab T4 demo
- `harness/` — Zero-leakage SHA-256 split manager (`data.py`), fast batched evaluator (`eval_fast.py`), coordinate parsers & soft-digit decoding (`models.py`)
- `strategies/` — `fast_adaptive.py`, `trained_zoom.py`, `learned_meta_arbiter.py`
- `train/` — `mega_corpus_builder.py`, `cascade_super_labeler.py`, `distill_v2_opd.py`, `grpo.py`, `evolve_merge.py`
- `sdk/holo_grounder.py` — Drop-in Python SDK & OpenAI-compatible `/ground` HTTP server
- `analysis/` — `fuse_pure_08b_cascade.py`, `fuse_dual_4k_arbiter.py`, `export_frontier_showcase.py`, `render_demo_video.py`
- `tests/` — 123 passing unit & integration tests (`PYTHONPATH=. pytest -q`)

---

Built with deep appreciation for **H Company** (`Hcompany/Holo-3.1-0.8B` and `Hcompany/Holo4-27B`) and the open GUI grounding community (`ScreenSpot-Pro`, `OSWorld-G`, `GUI-Agent/grounding-leaderboard`).

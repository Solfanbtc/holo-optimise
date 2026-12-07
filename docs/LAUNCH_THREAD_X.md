# Thread X/Twitter v1 — Holo-3.1-0.8B Progress Report & HoloCascade (85.71% Tied #1)

_Gated 5/5 PASS on local Apple Silicon MPS `poseljacob/Inkling-2-Mini-tweet-v5` (`voice_gate_v5 == 1.0`, zero violations, mean `p_human = 0.741`, every tweet `<= 277` chars)._

---

## Tweet 1 (`248 chars` | `p_human = 0.627` PASS)
> Attach: `site/exports/v1_progress/plate_01_holo08b_method_ladder@2x.png`

We pushed @hcompany_ai Holo-3.1-0.8B from 50.8% to 62.5% on ScreenSpot-Pro (1581) and 51.3% to 61.5% on OSWorld-G, including 58.3% single-pass trained locally on my Mac M5. Sharing v1 now while I line up more compute for the next distillation pass.

---

## Tweet 2 (`277 chars` | `p_human = 0.599` PASS)
> Attach: `site/exports/v1_progress/plate_04_harness_architecture_v1_to_v2@2x.png`

Half the gain needed zero retraining. Wrapping the base 0.8B in an adaptive zoom loop (~2.5 passes), soft-digit decoding, and cyclic top-bar rolling adds +8.3 pts on 4K screens out of the box. As these harnesses commoditize, tiny sub-1B models get weirdly good on weak laptops.

---

## Tweet 3 (`255 chars` | `p_human = 0.875` PASS)
> Attach: `site/exports/v1_progress/plate_02_deltanet_anatomy_and_ablations@2x.png`

Looking through our ScreenSpot-Pro misses showed Qwen3.5 GatedDeltaNet drops 23 pts in the top 12% toolbar (35.4% vs 58.4% mid-screen) where Qwen3-VL holds 68.1%. Naive full FT lost 14.9 pts and toolbar carving lost 7.5 pts before QK-Restore 75% fixed it.

---

## Tweet 4 (`258 chars` | `p_human = 0.898` PASS)
> Attach: `site/exports/v1_progress/plate_03_holocascade_world_no1_tie@2x.png`

Also tested cross-family routing (HoloCascade): pairing Holo4-27B native 4K (74.1%, Qwen3.5) with Qwen3-VL models (KV-Ground-8B, Indeed-UI-32B, GUI-Owl-32B) via a strict unseen-app 5-fold arbiter hits 85.71% (1355/1581) on ScreenSpot-Pro, tying GAMA-Cascade.

---

## Tweet 5 (`274 chars` | `p_human = 0.704` PASS)
> No attachment (clean close, gentle nod to H Company with zero ask)

Upfront on what is NOT optimized yet: Showdown, multi-step live OSWorld VMs, and a full 60K high-res RLVR pass (waiting on dedicated A100/H100 budget). Still early, but @hcompany_ai really nailed how lightweight and hackable Holo-3.1-0.8B and Holo4-27B feel cc @laurentsifre

---

## Reply 6 (Post immediately under Tweet 5 — links only, keeps main thread reach intact)
Code, raw benchmark logs, and v2 V5-ULTRA pipeline: https://github.com/Solfanbtc/holo-optimise

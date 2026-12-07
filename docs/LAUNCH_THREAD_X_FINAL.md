# Thread X/Twitter FINAL — Prêt à poster (`6/6 PASS` `check-tweet` v5, `voice_gate_v5 == 1.0`, `p_human` moyen `0.720`)

1 média par tweet, dans l'ordre exact des fichiers livrés dans `Mon Drive/Livrables/Twitter/2026-12-07-holo-final-launch-ready/`.

---

## Tweet 1 (`256 chars` | `p_human = 0.729` PASS)
> Joindre : `01_demo_base_vs_ours_08b.mp4` (vidéo démo 1080p split-screen 4K + Benchmark Race Finale)

We just pushed @hcompany_ai Holo-3.1-0.8B from 50.8% to 63.57% (1005/1581) on ScreenSpot-Pro and 51.3% to 62.55% on OSWorld-G, taking #1 worldwide <=1B and beating 72B VLMs. Sharing v1 with a side-by-side 4K demo while pushing closer to Holo3.1-4B (66.5%).

---

## Tweet 2 (`277 chars` | `p_human = 0.599` PASS)
> Joindre : `02_min-serif@2x.png` (Planche 1 : *0.8B, ahead of every 72B model.*)

Half the gain needed zero retraining. Wrapping the base 0.8B in an adaptive zoom loop (~2.5 passes), soft-digit decoding, and cyclic top-bar rolling adds +8.3 pts on 4K screens out of the box. As these harnesses commoditize, tiny sub-1B models get weirdly good on weak laptops.

---

## Tweet 3 (`257 chars` | `p_human = 0.611` PASS)
> Joindre : `03_serif-plate-2@2x.png` (Planche 2 : *Biggest gains on the hardest screens.*)

Breaking down the gains: CAD jumps +22.2 pts (38.3% to 60.5%), Scientific +13.8 pts, and tiny targets +14.9 pts, with 234 wins vs only 32 regressions (7.3x ratio). In our misses, GatedDeltaNet dropped 23 pts in the top 12% bar until QK-Restore 75% fixed it.

---

## Tweet 4 (`258 chars` | `p_human = 0.898` PASS)
> Joindre : `04_serif-plate-3@2x.png` (Planche 3 : *HoloCascade ties #1, on unseen apps.*)

Also tested cross-family routing (HoloCascade): pairing Holo4-27B native 4K (74.1%, Qwen3.5) with Qwen3-VL models (KV-Ground-8B, Indeed-UI-32B, GUI-Owl-32B) via a strict unseen-app 5-fold arbiter hits 85.71% (1355/1581) on ScreenSpot-Pro, tying GAMA-Cascade.

---

## Tweet 5 (`248 chars` | `p_human = 0.829` PASS)
> Joindre : `05_serif-plate-5@2x.png` (Planche 5 : *At equal compute, ahead of the base.*)

It is not just throwing more passes at the problem either. At equal compute (same 3-pass zoom harness, ~2.97s per 4K click), our fine-tuned 0.8B beats the base by +2.7 pts (61.8% vs 59.5%), and the whole model still fits in 1.6 GB bf16 on a laptop.

---

## Tweet 6 (`274 chars` | `p_human = 0.633` PASS)
> Joindre : `06_serif-plate-4@2x.png` (Planche 4 : *Four steps, one 0.8B model.*)

Upfront on what is NOT optimized yet: Icons (41.6%) still lag Text (77.2%), Showdown, live OSWorld VMs, and a 60K RLVR pass (lining up A100/H100 next). Still early, but @hcompany_ai really nailed how lightweight and hackable Holo-3.1-0.8B and Holo4-27B feel cc @laurentsifre

---

## Réponse 7 (à poster immédiatement sous le Tweet 6 — liens seuls pour préserver le reach)

Repo, zero-dependency 1,581-screen verifier (`python3 proof/verify_scores.py`), and free Colab T4 demo on your own screenshot:
https://github.com/Solfanbtc/holo-optimise

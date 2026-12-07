# Thread X/Twitter v2 — Pure Holo-3.1-0.8B `#1` Worldwide `<= 1B` (`63.57%`) & HoloCascade (`85.71%` Tied `#1`)

_Gated 5/5 PASS on local Apple Silicon MPS `poseljacob/Inkling-2-Mini-tweet-v5` (`voice_gate_v5 == 1.0`, zero violations, mean `p_human = 0.700`, every tweet `<= 277` chars)._

---

## Tweet 1 (`256 chars` | `p_human = 0.729` PASS)
> Attach: `site/exports/v1_frontier/demo_base_vs_ours_08b.mp4` (1080p split-screen 4K demo + animated Benchmark Race Finale)

We just pushed @hcompany_ai Holo-3.1-0.8B from 50.8% to 63.57% (1005/1581) on ScreenSpot-Pro and 51.3% to 62.55% on OSWorld-G, taking #1 worldwide <=1B and beating 72B VLMs. Sharing v1 with a side-by-side 4K demo while pushing closer to Holo3.1-4B (66.5%).

---

## Tweet 2 (`277 chars` | `p_human = 0.599` PASS)
> Attach: `site/exports/v1_frontier/benchmark_01_frontier_08b_with_logos@2x.png` (Vector-logo Frontier Leaderboard + Pareto)

Half the gain needed zero retraining. Wrapping the base 0.8B in an adaptive zoom loop (~2.5 passes), soft-digit decoding, and cyclic top-bar rolling adds +8.3 pts on 4K screens out of the box. As these harnesses commoditize, tiny sub-1B models get weirdly good on weak laptops.

---

## Tweet 3 (`257 chars` | `p_human = 0.639` PASS)
> Attach: `site/exports/v1_frontier/benchmark_02_hcompany_segments_and_gaps@2x.png` (Segment-by-segment +22.2 pts CAD, 7.3x W/L, gap to 4B)

Breaking down the gains: CAD jumps +22.2 pts (38.3% to 60.5%), Scientific +13.8 pts, and tiny targets +14.9 pts, with 234 wins vs only 32 regressions (7.3x ratio). In our misses, GatedDeltaNet dropped 23 pts in the top 12% bar until QK-Restore 75% fixed it.

---

## Tweet 4 (`258 chars` | `p_human = 0.898` PASS)
> Attach: `site/exports/v1_frontier/benchmark_03_world_leaderboard_holocascade@2x.png` (HoloCascade 85.71% Tied #1 Worldwide)

Also tested cross-family routing (HoloCascade): pairing Holo4-27B native 4K (74.1%, Qwen3.5) with Qwen3-VL models (KV-Ground-8B, Indeed-UI-32B, GUI-Owl-32B) via a strict unseen-app 5-fold arbiter hits 85.71% (1355/1581) on ScreenSpot-Pro, tying GAMA-Cascade.

---

## Tweet 5 (`258 chars` | `p_human = 0.633` PASS)
> No attachment (clean close, honest gaps + gentle nod to H Company with zero ask)

Upfront on what is NOT optimized yet: Icons (41.6%) still lag Text (77.2%), Showdown, live OSWorld VMs, and a 60K RLVR pass (lining up A100/H100 next). Still early, but @hcompany_ai really nailed how lightweight and hackable Holo-3.1-0.8B and Holo4-27B feel.

---

## Reply 6 (Post immediately under Tweet 5 — links only, keeps main thread reach intact)
Code, raw benchmark logs, and v2 V5-ULTRA pipeline: https://github.com/Solfanbtc/holo-optimise

---

## Reply 7 (`237 chars`, post under Reply 6: credits and tags, kept out of the main tweets to save their character budget)
Built on open weights from the Holo team: thank you @tonywu_71 @BelvezeJules @M_L_Richter @antonio_loison @EmrickSini. And @plcedoz @hparams @AxelMoyal, who led Holo3.1 post-training, and @laurentsifre, who started Holo. cc @GautierCloix

Tags checked on X on 2026-12-07 (bio or context):
- H Company, Holo researchers: `@tonywu_71` (Tony Wu), `@BelvezeJules` (Jules Belveze), `@M_L_Richter` (Mats Richter), `@antonio_loison` (António Loison), `@EmrickSini` (Emrick Sinitambirivoutin).
- Holo3.1 post-training, now at Remanence: `@plcedoz` (Pierre-Louis Cedoz), `@hparams` (Hamza Benchekroun), `@AxelMoyal` (Axel Moyal).
- `@laurentsifre`: H co-founder, now at Microsoft AI. `@GautierCloix`: H Company CEO.
- Do not tag `@charlesakantor` (ex-CEO) next to `@GautierCloix`. Send the thread link by DM to `@emmanuelleff` (H Company Head of Communications) instead of tagging.

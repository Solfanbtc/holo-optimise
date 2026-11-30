# MEMORY — Holo-Optimise (`Hcompany/Holo-3.1-0.8B` -> `70%+` ScreenSpot-Pro)

*Dernière mise à jour : 30 nov. 2026 (`08h54` CET) — Branche `feat/arbiter-and-data`, PR #2 (`70` tests au vert).*

## 1. Objectif & Position actuelle
- **Cible** : pousser `Hcompany/Holo-3.1-0.8B` (`Qwen3_5ForConditionalGeneration`, `vocab=248 320`, Apache 2.0) au maximum théorique de `800M` paramètres sur `ScreenSpot-Pro` (`n=1 581`), `OSWorld-G` (`n=470`) et `ScreenSpot-v2` (`n=379`), avec latence `< 150–350 ms/clic`.
- **Second Brain Obsidian vivant** : `/Users/paul/vault/post-training/` + moteur RAG hybride `ptbrain` (`SQLite FTS5 BM25`, `< 5 ms`, `13` notes, `0` wikilink cassé).

## 2. Scoreboard vérifié (chiffres bruts `report.json` / `predictions.jsonl` sur Drive)
- **`ScreenSpot-v2` (`dev_confirm`, `n = 379`)** : `88,92 %` (`1 500 ms`) -> **`91,82 %`** (**`v2opd27_qk75` 1-passe, `+2,90 pts`, `p = 0,0433` significatif, Texte `96,8 %`, `205 ms`** !).
- **`OSWorld-G` COMPLET (`n = 470`)** :
  - Baseline 1-passe : `51,28 %` (`1 397 ms`)
  - **`v2opd27_qk75` 1-passe** : **`57,66 %`** (**`+6,38 pts`, `p = 1,76e-4`, `132 ms` = `10,6x` plus rapide !**, Icônes `+8,3 pts`, Texte `+4,9 pts`)
  - **`v2opd27_qk75_reground`** : **`60,85 %`** (**`+9,57 pts`, `p = 2,52e-6`, `271 ms` = `5,1x` plus rapide que la baseline 1-passe !**, Icônes `58,3 %`, Texte `62,9 %`).
- **`ScreenSpot-Pro` Seed-42 (`n = 200`)** :
  - Baseline 1-passe : `55,50 %` -> **`v2opd27_qk75` 1-passe : `59,50 %`** (**`+4,00 pts`, `276 ms`**)
  - **`Holo4-27B` `RecZoom`** : **`67,50 %`** (**`+12,00 pts`, `p = 7,2e-4`, Icônes `50,0 %` (+17,6 pts)**)
  - **`RLOO` `Pure RecZoom`** : **`67,00 %`** (**`+11,50 pts`, `p = 4,3e-4`, Texte `78,8 %`**)
  - **Routeur `2x 0.8B` (`Holo4-27B` + `Base`)** : **`69,00 %`** (`+13,50 pts`, union Oracle **`76,00 %`** = `+5,5 pts` au-dessus de `Holo-3.1-4B` `70,50 %` !).
- **`ScreenSpot-Pro` COMPLET (`n = 1 581`)** :
  - Baseline `0.8B` : `50,79 %` (`1 866 ms`)
  - **`v2opd27_qk75_zc` (mono-modèle `0.8B` + Zoom Consistency + DiMo-GUI)** : **`61,80 %`** (**`+11,01 pts`, `p = 2,10e-23`, Icônes `38,74 %`, Texte `76,05 %`**) — **Calibration gratuite prouvée** : `zc >= 0,85` (`82 %` des écrans) = **`69,5 %`** vs `zc < 0,85` (`18 %`) = **`26,7 %`** (**`+42,8 pts` d'écart !**)
  - **`v2opd27_qk75_reground` (mono-modèle `0.8B` rapide)** : **`61,54 %`** (**`+10,75 pts`, `p = 2,88e-24`, `813 ms` = `2,3x` plus rapide que base 1-passe !**)
  - **`Routeur 2x 0.8B` (`v2opd27_qk75_reground` + `Base RecZoom v2`)** : **`62,49 %`** (**`+11,70 pts`, `p = 3,73e-29`, Icônes `40,40 %` (+13,1 pts !), Texte `76,15 %`**) — **Union Oracle 4x `0.8B` = `71,73 %` (`1 134/1 581`) !**
  - En cours sur GPU #2 (`L4`) : `full_sspro_base08b_zc` (`n = 1 581`) pour routage géométrique `zc(V2-27B)` vs `zc(Base)` !

## 3. Modules ML codés & testés (`feat/arbiter-and-data`, `70` tests unitaires)
- **Inférence & Routage** :
  - `harness/eval_fast.py` : batching groupé par résolution (`bucket_rows_by_size`, `0 %` parse fail), modes `baseline`, `recursive_zoom`, `recursive_zoom_reground`, `zoom_consistency` (avec journalisation géométrique `zc_12`, `zc_23`, `zoom_consistency` + récupération élargie DiMo-GUI `0,60x@1,8x`).
  - `strategies/zoom_consistency.py` & `harness/eval_router.py` : **Om Labs Zoom Consistency** (`zc = max(0, 1 - 2*drift/crop_diag)`) + routeur multi-spécialistes sans calibration ni floutage de pixel.
  - `strategies/reground_arbiter.py` : arbitre natif **Self-Consistency Re-Grounding** + vote pondéré par grossissement (`1,0 / 2,0 / 2,4 / 2,8`).
- **Post-Training, Distillation, RL & Fusion** :
  - `train/distill_v2_opd.py` : V2 OPD complet (`GUI-SD 10:3:1`, `50 %` On-Policy GKD, Visual Spotlight, Hidden-State Cosine Alignment, `DistiLLM` `Skew Reverse-KL`, Sakana `--taid`, UC Merced `--copd`).
  - `train/grpo.py` : `GUI-G²` + `GUI-G1` + **RLOO non biaisé (`Look Back`)** + guard VRAM `< 45 Go` (`grad_ckpt` auto L4 & A100-40GB).
  - `train/evolve_merge.py` : Fusion anatomique TIES bloc par bloc + **`--qk-restore`** (`Holo4`).
  - `train/zoom_writeback.py`, `train/dataspace_mle.py`, `train/loopres_qwen35.py`, `train/cache_teacher_logits.py`.
  - `scripts/run_grand_finale_ultra.sh` : pipeline autonome Stages A–E (`V2-OPD-35B-QK75`, `Holo4-0.8B-Ultra`, `D2RL RLOO`, Routeur Zoom Consistency & FULL `1 581`).

## 4. Checkpoints majeurs sur Google Drive (`Mon Drive/holo-optimise-runs/checkpoints/`)
- `holo4_08b_v2_opd_27b/merged_model` + **`holo4_08b_v2_opd_27b_qk75`** (record absolu 1-passe & OSWorld-G **`60,85 %`** !)
- `holo4_08b_v2_opd_35b/merged_model` (`Holo4-35B-A3B` MoE — `91,82 %` SS-v2 & `54,47 %` OSWorld-G coord réelles avant `QK-Restore` !)
- `holo4_08b_holo27b_rloo/grpo_merged_model`, `holo4_08b_from_venus2_9b/merged_model`, `holo4_08b_from_holo4_27b/merged_model`, `holo4_08b_writeback_r1/merged_model`, `holo4_08b_super4_ties_qk75`.

## 5. Impasses prouvées (NE PAS RÉPÉTER)
1. Zoom sans upscale (`-4,5 pts`). 2. Dual-image (`-14,23 pts`). 3. Prompt natif sans JSON (`23,2 %`). 4. SubPatchShift sans upscale (`+0,0 pt`, `3x` lent). 5. Full-FT ViT sur ShowUI bruité (`-3,83 pts`). 6. Batching mixte / `stop_strings` en `bs > 1`. 7. CoT non vérifié en RL. 8. Vérificateur `"Yes/No"` zéro-shot (`-3,0 pts` sur SS-Pro). 9. Moyenner deux clics de spécialistes à `> 0,5 %` diag (`-2,5 pts` sur micro-icônes). 10. Poids syntaxe JSON `0,5` dans `GUI-SD 10:3:1` sans `QK-Restore` (tronque `"y"` sur MoE 35B).

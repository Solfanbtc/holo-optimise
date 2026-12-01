# MEMORY — Holo-Optimise (`Hcompany/Holo-3.1-0.8B` -> `70%+` ScreenSpot-Pro)

*Dernière mise à jour : 1 déc. 2026 (`07h19` CET) — Branche `feat/arbiter-and-data`, PR #2 (`99` tests au vert).*

## 1. Objectif & Position actuelle
- **Double cible** :
  1. **`#1` mondial `< 1B` & Grounding UI Card H Company (6 benchmarks)** : pousser `Hcompany/Holo-3.1-0.8B` vers `69–74 %` sur `ScreenSpot-Pro` et `~78–80 %` de moyenne sur les 6 benchmarks H Company (`ScreenSpot-v2 1 272`, `WebClick 1 634`, `Showdown 557`, `GroundUI-1K 1 000`, `OSWorld-G 470`, `ScreenSpot-Pro 1 581`).
  2. **Top 3 mondial absolu (`> 85,1 %`) sur `ScreenSpot-Pro`** via `HoloCascade 5-Way KDE` (`Indeed-UI-32B` `74,07 %` + `GUI-Owl-1.5-32B` `74,19 %` + `KV-Ground-8B` `72,61 %` + `Holo4-27B` `70,40 %` + `Holo-0.8B` `61,80 %`) — **déjà à `79,13 %` (`1 251 / 1 581`)**, **`+4,94 pts` devant tout 32B seul**, **bat `Holo2-235B-A22B Agentic` (`78,5 %`, `#7` mondial)** en `1920px` sans Finalizer 4K, avec un **Oracle 5-voies de `91,08 %` (`1 440 / 1 581`)** !
  3. **Labellisation Soft-Digit `10-way` en cours sur A100-80GB** : `preds_kv_ground_8b.jsonl` déjà à `1 900 / 2 500` (`81,68 %`, `dp=1 900`) -> enchaîne les 5 autres familles puis `Holo-0.8B-V3-Super` + 6 LoRA domaine !
- **Second Brain Obsidian vivant** : `/Users/paul/vault/post-training/` + moteur RAG hybride `ptbrain` (`SQLite FTS5 BM25`, `< 5 ms`, `13` notes, `0` wikilink cassé).

## 2. Scoreboard vérifié (chiffres bruts `report.json` / `predictions.jsonl` sur Drive)
- **`ScreenSpot-v2` (`dev_confirm`, `n = 379`)** : `88,92 %` (`1 500 ms`) -> **`91,82 %`** (**`v2opd27_qk75` & `ultra_v2_qk85` 1-passe, `+2,90 pts`, `p = 0,0433`, Texte `96,8 %`, `205 ms`** !).
- **`OSWorld-G` COMPLET (`n = 470`)** :
  - Baseline 1-passe : `51,28 %` (`1 397 ms`)
  - **`v2opd27_qk75` 1-passe** : **`57,66 %`** (**`+6,38 pts`, `p = 1,76e-4`, `132 ms` = `10,6x` plus rapide !**)
  - **`v2opd27_qk75_reground`** : **`60,85 %`** (**`+9,57 pts`, `p = 2,52e-6`, `271 ms` = `5,1x` plus rapide !**)
  - **`v2opd27_qk75_zc` (NOUVEAU RECORD MONO-MODÈLE)** : **`61,06 %`** (**`+9,78 pts`, Icônes `59,7 %`, Texte `62,1 %`, `0 %` pf**)
  - **`HoloCascade 3x 0.8B` (`tau=0,88`, `1,46` appels moy.)** : **`61,49 %`** (**`+10,21 pts` vs baseline**, bat `GTA1-7B` `60,1 %` de `+1,39 pts`, Oracle `65,11 %` !).
- **`ScreenSpot-Pro` Seed-42 (`n = 200`)** :
  - Baseline 1-passe : `55,50 %` -> **`v2opd27_qk75` & `ultra_v2_qk75` 1-passe : `59,50 %`** (**`+4,00 pts`, `276 ms`**)
  - **`ultra_v2_qk75_zc`** : **`67,00 %`** (**`+11,50 pts`, `p = 1,17e-4`, Texte `79,5 %`**) ; **`ultra_v2_qk85_zc`** : **`66,50 %`**
  - **`HoloCascade 2x 0.8B` (`qk75` + `qk85`, `1,23` appels moy.)** : **`68,00 %`** (Oracle `69,50 %`) ; **`Holo4-27B` `RecZoom` : `67,50 %`** ; **Routeur `2x 0.8B` : `69,00 %`**.
- **`ScreenSpot-Pro` COMPLET (`n = 1 581`)** :
  - Baseline `0.8B` : `50,79 %` (`1 866 ms`)
  - **`v2opd27_qk75_zc` (mono-modèle `0.8B` + Zoom Consistency + DiMo-GUI)** : **`61,80 %`** (**`+11,01 pts`, `p = 2,10e-23`, `zc >= 0,85` -> `69,5 %` sur `82 %` des écrans vs `26,7 %` sur `18 %`**)
  - **`Routeur 2x 0.8B` (`v2opd27_qk75_reground` + `Base RecZoom v2`)** : **`62,49 %`** (**`+11,70 pts`, `p = 3,73e-29`, Icônes `40,40 %`**, bat `Holo2-8B`, `UI-Venus-72B`, `Qwen3-VL-235B-Thinking`, Oracle 4-way **`71,73 %`**).

## 3. Modules ML codés & testés (`feat/arbiter-and-data`, `94` tests unitaires)
- **V3 Super-Distillation, Cascade & Agent Computer-Use** :
  - `train/distill_v2_opd.py` : `GUI-SD 10:3:1` (clés JSON `2,0`), `50 %` On-Policy GKD, **Quality-Aware Prefix Gate** (*Trust the Right Teacher*, oct. 2026), **Cross-Tokenizer Exact 10-Way Soft-Digit KL**, **Tsinghua/ByteDance `W2S-OPD`**, UC Merced `--copd`, Sakana `--taid`, Hidden-State Cosine Alignment.
  - `train/distill_multi_teacher.py` : labellisation Multi-Teachers (`Indeed-UI-32B`, `KV-Ground-8B`, `GUI-Owl-1.5-32B`, `Holo4-27B`) avec extraction Soft-Digit `10-way`, matrice de champions par catégorie (`Dev/Creative/CAD/Scientific/Office/OS`), purge bruit `~30 %`, trajectoires de zoom (`1.0x / 0.50x / 0.25x`) et splits 6 LoRA domaine.
  - `strategies/holo_cascade.py` : contrôleur 3 étages cross-familles (`Fast-Accept` + `Cross-Family Consensus` + `Unmarked Joint-Crop Finalizer`).
  - `strategies/mbr_multimode.py`, `strategies/ocr_contour_snap.py`, `train/train_abstention_lora.py`, `train/gui_actor_v2p.py`.
  - `harness/data.py` : suite complète des **6 benchmarks H Company** (`--prepare hcompany_card`).
  - `agent/computer_use_agent.py` : agent Computer-Use découplé (`Planner -> Holo-0.8B -> Abstention Replan + Escalade ZC`).
  - `scripts/run_v3_super_distill_and_cascade.sh` : lanceur continu 2 pistes (`teachers_and_cascade` + `student_v3_distill`).

## 4. Checkpoints majeurs sur Google Drive (`Mon Drive/holo-optimise-runs/checkpoints/`)
- `holo4_08b_v2_opd_27b/merged_model` + **`holo4_08b_v2_opd_27b_qk75`** (record absolu 1-passe & OSWorld-G **`60,85 %`** !)
- `holo4_08b_v2_opd_35b/merged_model` (`Holo4-35B-A3B` MoE — `91,82 %` SS-v2 & `54,47 %` OSWorld-G coord réelles avant `QK-Restore` !)
- `holo4_08b_holo27b_rloo/grpo_merged_model`, `holo4_08b_from_venus2_9b/merged_model`, `holo4_08b_from_holo4_27b/merged_model`, `holo4_08b_writeback_r1/merged_model`, `holo4_08b_super4_ties_qk75`.

## 5. Impasses prouvées (NE PAS RÉPÉTER)
1. Zoom sans upscale (`-4,5 pts`). 2. Dual-image (`-14,23 pts`). 3. Prompt natif sans JSON (`23,2 %`). 4. SubPatchShift sans upscale (`+0,0 pt`, `3x` lent). 5. Full-FT ViT sur ShowUI bruité (`-3,83 pts`). 6. Batching mixte / `stop_strings` en `bs > 1`. 7. CoT non vérifié en RL. 8. Vérificateur `"Yes/No"` zéro-shot (`-3,0 pts` sur SS-Pro). 9. Moyenner deux clics de spécialistes à `> 0,5 %` diag (`-2,5 pts` sur micro-icônes). 10. Poids syntaxe JSON `0,5` dans `GUI-SD 10:3:1` sans `QK-Restore` (tronque `"y"` sur MoE 35B).

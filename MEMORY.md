# MEMORY — Holo-Optimise (`Hcompany/Holo-3.1-0.8B` -> `70%+` ScreenSpot-Pro)

*Dernière mise à jour : 30 nov. 2026 (`00h24` CET) — Branche `feat/arbiter-and-data`, PR #2.*

## 1. Objectif & Position actuelle
- **Cible** : pousser `Hcompany/Holo-3.1-0.8B` (`Qwen3_5ForConditionalGeneration`, `vocab=248 320`, Apache 2.0) de `50,79 %` à **`70 %+`** sur `ScreenSpot-Pro` (`n=1 581`), maximiser `OSWorld-G` (`n=470`), zéro oubli sur `ScreenSpot-v2` (`dev_confirm`, `n=379`), avec latence `< 150–350 ms/clic`.
- **Second Brain Obsidian vivant** : `/Users/paul/vault/post-training/` + moteur RAG hybride `ptbrain` (`SQLite FTS5 BM25`, `< 5 ms`, `11` notes, `0` wikilink cassé).

## 2. Scoreboard vérifié (chiffres bruts `report.json` / `predictions.jsonl` sur Drive)
- **`ScreenSpot-Pro` COMPLET (`n = 1 581`)** : `50,79 %` -> **`59,46 %`** (`+8,67 pts`, `p = 3,67e-18`, Icônes `+10,43 pts`, Texte `+7,57 pts`) en `0.8B` base + `RecursiveZoom v2`.
- **`ScreenSpot-Pro` Seed-42 (`n = 200`)** : `55,50 %` -> `65,00 %` (`Base + RecZoom`) -> **`67,50 %`** (**`Holo4-27B` distillé + `RecZoom`**, **`+12,00 pts`**, `p = 0,00072`, **Icônes `32,4 % -> 50,0 %`, `+17,6 pts`**, à `3,0 pts` de `Holo-3.1-4B` `70,5 %` !).
- **`OSWorld-G` COMPLET (`n = 470`)** : `51,28 %` (`1 397 ms`) -> `52,77 %` (`UI-Venus-2-9B` 1-passe, `129 ms`) -> `58,09 %` (`RecZoom v2`) -> **`58,30 %`** (`full_oswg_08b_tournament`, `+7,02 pts`, `p = 0,00012`, **`344 ms` P50**, `4x` plus rapide que base !).
- **`ScreenSpot-v2` (`dev_confirm`, `n = 379`)** : `88,92 %` -> **`89,18 %`** (`UI-Venus-2-9B` 1-passe, `176 ms`, zéro oubli).

## 3. Architecture des modules ML codés & testés (`feat/arbiter-and-data`)
- **Évaluation rapide & Harnais d'inférence** :
  - `harness/eval_fast.py` : batching regroupé par résolution exacte (`bucket_rows_by_size`, élimine la corruption *left-padding* sur `GatedDeltaNet`), modes `baseline`, `recursive_zoom`, `recursive_zoom_verified`, `recursive_zoom_tournament`, `recursive_zoom_reground`.
  - `strategies/upscaled_zoom.py` : `UpscaledZoomStrategy` (`0,45x @ 2,0x`) et `RecursiveUpscaledZoomStrategy` (`0,50x@2x -> 0,25x@2,5x`).
  - `strategies/reddot_verifier.py` : vérificateur 1-token point rouge.
  - `strategies/reground_arbiter.py` : arbitre natif **Self-Consistency Re-Grounding** + vote pondéré par grossissement (`1,0 / 2,0 / 2,4 / 2,8`) + micro-raffinage sous-pixel.
- **Post-Training, Distillation & Fusion** :
  - `train/distill_online.py` : LoRA complet `Qwen3.5` (`GatedDeltaNet` + `PatchMerger`, `r=64`, `47,4 M` params), NF4 4-bit, `GUI-SD` Visual Spotlight (`teacher_hit_rate 80 %+`).
  - `train/distill_v2_opd.py` : `GUI-SD 10:3:1` digit Reverse-KL + True On-Policy GKD (`50 %`) + alignement des états cachés (jeté à l'export -> 100 % drop-in).
  - `train/cache_teacher_logits.py` : cache compressé Top-32 inspiré de `DistillKit`.
  - `train/grpo.py` : `GUI-G²` gaussienne 2D + `GUI-G1` + **RLOO non biaisé (`Look Back`, `2611.29259`)** + micro-batching auto (`mb_size=1 + grad_ckpt` sous 32 Go pour L4).
  - `train/zoom_writeback.py` : **Zoom Write-Back** (*Learning from Recurrence* `2611.33468` + *Compositional Harnesses* `2611.28298`).
  - `train/dataspace_mle.py` : **CMU Data-Space Specialist MLE Replay** (`2611.33102`) pour fusionner les spécialistes sans interférence de poids.
  - `train/evolve_merge.py` : **Fusion anatomique TIES bloc par bloc** (`vision_vit`, `vision_merger`, `llm_early`, `llm_late`, `lm_head`).
  - `train/loopres_qwen35.py` : **LoopRes** (`2611.31094`) avec *loop-aware keys* + *residual window* initialisés à l'identité exacte.

## 4. Checkpoints majeurs sur Google Drive (`Mon Drive/holo-optimise-runs/checkpoints/`)
- `holo4_08b_from_venus2_9b/merged_model` (terminé)
- `holo4_08b_from_holo4_27b/merged_model` (terminé -> **`67,50 %`** SS-Pro Seed-42, **Icônes `50,0 %`** !)
- `holo4_08b_ties_v1` (fusion anatomique TIES `Venus2 + Holo4-27B`, terminé)
- `holo4_08b_triple_teacher_soup` (soupe triple prof, terminé)
- En cours sur 3 GPU Colab (`142,5 Go` VRAM) :
  - **GPU #1 (`A100-40GB`)** : `holo4_08b_final_grpo` (400 steps `GUI-G²` GRPO).
  - **GPU #2 (`L4-22,5GB`)** : évals `Holo4-27B` + `RLOO` `Look Back` + `ScreenSpot-Pro` complet `1 581`.
  - **GPU #3 (`A100-80GB`)** : évals `holo4_08b_ties_v1` -> `Zoom Write-Back` -> V2 OPD `Holo4-35B-A3B` MoE.

## 5. Impasses prouvées (NE PAS RÉPÉTER)
1. Zoom sans upscale (`-4,5 pts`). 2. Dual-image (`-14,23 pts`). 3. Prompt natif sans JSON (`23,2 %`). 4. SubPatchShift sans upscale (`+0,0 pt`, `3x` lent). 5. Full-FT ViT sur ShowUI bruité (`-3,83 pts` OSWorld-G). 6. Batching `eval_fast` avec résolutions mixtes ou `stop_strings` (`18` parse_fails sur `1 581`). 7. CoT texte non vérifié en RL (`2611.26863`). 8. Prompt `"Yes/No"` zéro-shot non calibré sur `0.8B` (remplacé par `reground_arbiter.py`).

## 6. Prochaines étapes prioritaires
1. Récolter à `00h42` les résultats de `holo4_08b_ties_v1`, `Zoom Write-Back`, `RLOO` et `GRPO`.
2. Tester `--mode recursive_zoom_reground` sur notre meilleur checkpoint (`Holo4-27B` / `TIES` / `Write-Back`) pour franchir **`70 %+`** sur `ScreenSpot-Pro` et **`62 %+`** sur `OSWorld-G`.
3. Lancer **CMU Data-Space MLE Replay** (rollouts `Holo4-27B` + `UI-Venus-2-9B` + `0.8B RecZoom` 4K + `Base dev_search`) pour pousser le **1-passe** au-dessus de `60 %+` tout en brisant les `72 %+` en zoom.
4. Tester **`LoopRes` 2-boucles** sur `Qwen3.5-0.8B` + évaluation officielle finale `likaixin2000/ScreenSpot-Pro-GUI-Grounding` + Pareto latence + export HuggingFace BF16/GGUF.

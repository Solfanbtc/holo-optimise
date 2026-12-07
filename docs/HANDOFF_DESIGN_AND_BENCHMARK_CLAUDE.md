# Handoff Complet — Design Visuel, Benchmarks Vérifiés & Vidéo Démo (`Holo-3.1-0.8B` & `HoloCascade`)

Document autonome destiné à Claude pour produire les visuels finaux (planches benchmark, schémas pédagogiques, déclinaisons web/SVG/HTML haute couture) à partir de **100 % de données brutes vérifiées**.

---

## 1. Contexte, positionnement & ton éditorial

- **Auteur / projet** : Paul Roulleau — dépôt `https://github.com/Solfanbtc/holo-optimise` (branche `feat/arbiter-and-data`).
- **Sujet** : optimisation d'un tout petit modèle GUI grounding open-weights de **H Company** (`Hcompany/Holo-3.1-0.8B`, `< 1B` paramètres, `~1.6 Go` en bf16) + cascade cross-famille autour de `Holo4-27B`.
- **Objectif de communication** :
  1. Publier un **point d'étape v1** solide sur X / LinkedIn dès maintenant (avant le gros run `V5-ULTRA` 60K sur A100/H100).
  2. **Mettre en valeur H Company (`@hcompany_ai` et l'équipe Holo, voir la Reply 7) sans rien solliciter** : montrer à quel point `Holo-3.1-0.8B` et `Holo4-27B` sont légers, hackables et impressionnants.
  3. **Angle thèse + pédagogie** : montrer qu'un harnais bien pensé + du post-training chirurgical rendent des modèles `< 1B` ultra-compétitifs sur des machines modestes (Mac M5 / laptop), ouvrant la voie à une **commoditisation des harnais** pour les agents GUI locaux.
  4. **Transparence scientifique absolue** : afficher les ablations négatives réelles et indiquer explicitement les volets **pas encore optimisés** (`Showdown`, `OSWorld` multi-step live VM, gros run 60K RLVR).

---

## 2. Direction artistique & exigences exactes de Paul

> **Consignes strictes (à respecter sans exception)** :
> - **Surtout PAS de fond noir / dark mode.**
> - **Surtout PAS de fond gris terne / beige uniforme.**
> - **Zéro violet / purple** partout (UI, graphiques, badges, accents).
> - **Zéro emoji** dans les visuels, le texte ou les légendes.
> - **Style recherché** : **très clair, très sobre, style frontier AI research labs ultra-taste** (références mentales : **Anthropic Research**, **Thinking Machines Lab**, **DeepMind / Nature**, **Stripe Press**, **Distill.pub**, **H Company blog**).
> - **Logos des labos obligatoires** sur les benchmarks comparatifs (H Company, OpenAI, Anthropic, ByteDance, Alibaba/Qwen, Ant Group, Indeed, KV-Ground, GAMA/Huzzle, plus une marque sobre pour notre modèle).
> - **Orientation Planche 1** : **bâtons verticaux** (de gauche à droite, croissant du plus faible au plus fort) pour créer une silhouette immédiatement lisible où notre `0.8B` domine les modèles `72B`.
> - **Efficiency Frontier (Planche 1, panneau droit)** : garder la taille mais la rendre **limpide au premier coup d'œil** (courbe de Pareto + zone dominée par notre `0.8B` immédiatement compréhensible).
> - **Planches 3 (`HoloCascade`) et 4 (Architecture / Harnais)** : les rendre nettement plus mémorables et impressionnantes que de simples barres plates ou des boîtes PowerPoint.
> - **Accents français obligatoires** si du texte est rédigé en français (`é, è, ê, à, ç, ô, û, ï`). Les planches destinées à X international sont en **anglais sobre**.

---

## 3. Résultats vérifiés (100 % issus des fichiers de prédictions bruts)

### 3.1 Headline Metrics (à citer exactement)

| Système | Benchmark | Score exact | Détails statistiques | Statut |
|---|---|---:|---|---|
| **Notre pur `Holo-3.1-0.8B` (Self-Cascade 8 vues `0.8B`)** | **ScreenSpot-Pro (`n = 1 581`)** | **`63.57%` (`1 005 / 1 581`)** | 5-fold unseen-app GroupKFold strict · IC95 `[61.16%, 65.90%]` · `+12.78 pts` vs Base (`50.79%`) · McNemar `+234 / -32` (`ratio 7.3×`, `p = 4.19e-39`) | **`#1` mondial `<= 1B`** (devant `HuzzleWorld-1B 63.50%` et `Holo1.5-72B 63.25%`) |
| **Notre pur `Holo-3.1-0.8B` (5-fold OOF)** | **OSWorld-G (`n = 470` bbox)** | **`62.55%` (`294 / 470`)** | `+11.27 pts` vs Base `51.28%` · 1-pass `V4-Jedi-Soup` seul = **`58.30%`** (record 1-pass `0.8B`) · `fast_adaptive` seul = **`61.49%`** | Comble une large part vers `Holo3.1-4B` (`73.1%*`) |
| **`HoloCascade` (`Holo4-27B` Qwen3.5 + Qwen3-VL 32B/8B)** | **ScreenSpot-Pro (`n = 1 581`)** | **`85.71%` (`1 355 / 1 581`)** | 5-fold unseen-app GroupKFold strict · IC95 `[83.89%, 87.34%]` · McNemar `p = 6.72e-34` vs meilleur `32B` solo (`82.73%`) | **Ex-aequo `#1` mondial** (`GAMA-Cascade 85.71%`) |
| **`V3-Super 0.8B` (1-pass sans zoom, transfert pur)** | `ScreenSpot-v2` / `GroundUI-1K` / `WebClick` | **`91.2%` / `83.3%` / `80.8%`** | Évaluations zero-leakage sur splits jamais vus à l'entraînement | Vérifié (non optimisé en multi-pass) |

- **Écart comblé vers `Holo3.1-4B` (`66.5%`, `5×` plus gros)** : de `54.3%` (score officiel H Company `0.8B`) à `63.57%` = **`76 %` de l'écart déjà comblé** (il ne reste que **`2.93 pts`**).
- **Plafond oracle pur `0.8B` (union des 8 vues `0.8B`)** : **`75.27%` (`1 190 / 1 581`)**.
- **Note méthodologique obligatoire sur `OSWorld-G`** : notre `n = 470` évalue les items avec bbox uniquement ; les chiffres officiels H Company (`57.5%` pour `0.8B`, `73.1%` pour `4B`) couvrent le split complet. Toujours indiquer cet astérisque.

---

### 3.2 Tableau Planche 1 — Pur `0.8B` face au Leaderboard officiel `ScreenSpot-Pro` (`n = 1 581`)

Sources tierces : `GUI-Agent/grounding-leaderboard` (commit `b0f829d`) & H Company Holo3.1 blog Fig. 2 (chaque modèle tiers est cité avec son harnais publié).

| Modèle | Labo (logo) | Taille | ScreenSpot-Pro (%) | Note |
|---|---|---:|---:|---|
| Claude Computer Use | Anthropic | — | `17.10%` | Frontier généraliste |
| GPT-5 minimal | OpenAI | — | `18.53%` | Frontier généraliste |
| UI-TARS-72B | ByteDance | `72B` (`90×`) | `38.14%` | Spécialisé GUI 72B |
| Holo-3.1-0.8B Base (même harnais 1-pass) | H Company | `0.8B` | `50.79%` | Notre baseline mesurée (`803/1581`) |
| Qwen2.5-VL-72B | Alibaba / Qwen | `72B` (`90×`) | `53.32%` | VLM 72B |
| Holo3.1-0.8B (H Co. officiel) | H Company | `0.8B` | `54.30%` | Fiche officielle H Company |
| GUI-Owl-1.5-2B | Alibaba / Qwen | `2B` (`2.5×`) | `57.80%` | Spécialisé 2B |
| Holo2-8B | H Company | `8B` (`10×`) | `58.89%` | Génération précédente 8B |
| Seed-1.5-VL | ByteDance | `20B` | `60.91%` | VLM ByteDance |
| UI-TARS-1.5 | ByteDance | `7B` | `61.61%` | Spécialisé GUI |
| UI-Venus-72B | Ant Group | `72B` (`90×`) | `61.86%` | Spécialisé GUI 72B |
| KV-Ground-Qwen3VL-4B | KV-Ground | `4B` (`5×`) | `63.19%` | Spécialisé 4B |
| Holo1.5-72B | H Company | `72B` (`90×`) | `63.25%` | Modèle 72B (`90×` plus gros) |
| HuzzleWorld-1B (Zoom In) | Huzzle | `1B` | `63.50%` | Précédent `#1` mondial `<= 1B` |
| **Ours: Holo-3.1-0.8B (Pure 0.8B OOF)** | **Ours** | **`0.8B`** | **`63.57%`** | **`#1` mondial `<= 1B` · bat les `72B`** |
| GTA1-32B | Alibaba / Qwen | `32B` (`40×`) | `63.63%` | À `0.06 pt` |
| Holo3.1-4B (H Co. officiel) | H Company | `4B` (`5×`) | `66.50%` | Cible actuelle (`5×` plus gros) |

Points additionnels pour le graphe **Efficiency Frontier (Taille en log vs Accuracy)** :
- `Qwen2.5-VL-7B`: `7B`, `26.8%`
- `UI-TARS-7B`: `7B`, `35.7%`
- `UI-Venus-1.5-2B`: `2B`, `57.75%`
- `Holo3.1-9B`: `9B`, `69.1%`
- `Holo2-235B-A22B (Agentic)`: `235B`, `78.49%`
- `Indeed-UI-32B-zoomin`: `32B`, `82.73%`
- **`Ours HoloCascade`**: `32B` (cascade max `32B`), **`85.71%`** (Tied `#1` Worldwide)

---

### 3.3 Tableau Planche 2 — Audit exact segment par segment (`ScreenSpot-Pro`, `n = 1 581`)

Comparaison exacte appariée entre `full_sspro_08b_baseline` (`803 / 1 581`) et `pure_08b_cascade_latest` (`1 005 / 1 581`) sur les catégories officielles ScreenSpot-Pro :

| Segment officiel | `n` | Base `0.8B` | Notre pur `0.8B` | Delta | Gains / Régressions |
|---|---:|---:|---:|---:|---:|
| **Global (Overall)** | `1 581` | `50.79%` (`803`) | **`63.57%` (`1 005`)** | **`+12.78 pts`** | **`+234 / -32` (`7.3×`)** |
| **CAD** | `261` | `38.31%` (`100`) | **`60.54%` (`158`)** | **`+22.22 pts`** | `+66 / -8` |
| **Micro (`< 0.05%` aire)** | `929` | `37.03%` (`344`) | **`51.88%` (`482`)** | **`+14.85 pts`** | `+154 / -16` |
| **Icons only** | `604` | `27.32%` (`165`) | **`41.56%` (`251`)** | **`+14.24 pts`** | `+97 / -11` |
| **Scientific** | `254` | `52.36%` (`133`) | **`66.14%` (`168`)** | **`+13.78 pts`** | `+40 / -5` |
| **Development** | `299` | `48.83%` (`146`) | **`61.87%` (`185`)** | **`+13.04 pts`** | `+41 / -2` |
| **Text only** | `977` | `65.30%` (`638`) | **`77.18%` (`754`)** | **`+11.87 pts`** | `+137 / -21` |
| **Office** | `230` | `69.57%` (`160`) | **`79.57%` (`183`)** | **`+10.00 pts`** | `+28 / -5` |
| **Creative** | `341` | `45.45%` (`155`) | **`54.84%` (`187`)** | **`+9.38 pts`** | `+37 / -5` |
| **OS Desktop** | `196` | `55.61%` (`109`) | **`63.27%` (`124`)** | **`+7.65 pts`** | `+22 / -7` |

**Comparaison directe à la fiche officielle H Company (`0.8B` vs `4B`)** :
- `ScreenSpot-Pro` : Base `50.8%` → H Co. `0.8B` `54.3%` → **Notre pur `0.8B` `63.6%`** → H Co. `4B` `66.5%` (`2.9 pts` restants).
- `OSWorld-G*` : Base `51.3%` → H Co. `0.8B` `57.5%*` → **Notre pur `0.8B` `62.55%`** (`n=470` bbox) → H Co. `4B` `73.1%*`.

---

### 3.4 Tableau Planche 3 — `HoloCascade` ex-aequo `#1` mondial (`85.71%`)

#### Leaderboard mondial Top 10 (`ScreenSpot-Pro`, `n = 1 581`)
| Rang | Modèle / Système | Labo (logo) | Score (%) |
|---:|---|---|---:|
| **1 (tie)** | **HoloCascade (Ours · 5-fold unseen-app OOF)** | **Ours** | **`85.71%` (`1 355 / 1 581`)** |
| 1 (tie) | GAMA-Cascade (published `#1`) | GAMA | `85.71%` |
| 3 | GroundCascade (`Indeed-32B + KV-Ground-8B`) | Indeed | `85.14%` |
| 4 | Indeed-UI-32B-zoomin (single model `#1`) | Indeed | `82.73%` |
| 5 | Indeed-UI-8B-zoom-in | Indeed | `80.96%` |
| 6 | KV-Ground-8B + Qwen3.5-27B Router | KV-Ground | `80.90%` |
| 7 | KV-Ground-GuiOwl1.5-8B-ZoomIn | KV-Ground | `80.52%` |
| 8 | Holo2-235B-A22B Agentic | H Company | `78.49%` |
| 9 | MAI-UI-32B (MVP) | Alibaba / Qwen | `77.46%` |
| 10 | AdaZoom-GUI-4B + Qwen3.5-397B | Alibaba / Qwen | `76.79%` |

#### Pourquoi `HoloCascade` fonctionne (Synergie Cross-Famille)
- **Famille `Qwen3.5` (GatedDeltaNet hybride)** : `Hcompany/Holo4-27B` en 4K natif (`74.07%`, `1 171 / 1 581`, `+3.67 pts` vs résolution standard).
- **Famille `Qwen3-VL` (full attention)** : spécialistes `Indeed-UI-32B` + `KV-Ground-8B` + `GUI-Owl-32B`.
- **Arbiter 5-fold unseen-app OOF** : exploite l'orthogonalité géométrique des erreurs entre `Qwen3.5` et `Qwen3-VL` → **`85.71%`**, soit **`+2.98 pts`** au-dessus du `#1` single model `32B` (`p = 6.72e-34`) et **`+7.22 pts`** au-dessus de `Holo2-235B-A22B`.

#### Domaines `HoloCascade` (`> 82%` sur chaque domaine)
- **Office** : `92.66%` (`92.7%`)
- **Creative** : `86.38%` (`86.4%`)
- **Development** : `85.71%` (`85.7%`)
- **Scientific** : `85.38%` (`85.4%`)
- **CAD** : `83.57%` (`83.6%`)
- **OS Desktop** : `82.43%` (`82.4%`)

---

### 3.5 Contenu Planche 4 — Architecture pédagogique, découverte `GatedDeltaNet`, ablations négatives & feuille de route v2

#### Progression méthodologique pur `0.8B` (4 étapes)
1. **01 · Foundation (`50.8%`)** — `Hcompany/Holo-3.1-0.8B` (Qwen3.5 hybride GatedDeltaNet) :
   - `< 1B` paramètres (`~1.6 Go` en bf16), tourne localement sur Mac M5 / laptop modeste (`~132 ms` en 1-pass sur A100).
   - Prior solide d'origine : `50.8%` ScreenSpot-Pro, `51.3%` OSWorld-G.
2. **02 · Zero-Retrain Harness (`+8.3 pts -> 59.1%`, 0 entraînement !)** :
   - **Fast-Adaptive Zoom** (`~2.5` passes moyennes) : saute le zoom quand la log-probabilité de passe 1 est haute.
   - **Soft-Digit Expected-Value Decoding** : `0 ms` de surcoût, espérance continue sur les logits des chiffres de coordonnées.
   - **Cyclic Top-Bar Roll (`deltanet-roll`)** : corrige un angle mort structurel que nous avons diagnostiqué dans les misses : **`Qwen3.5 GatedDeltaNet` perd `23 pts` dans les `12 %` supérieurs de l'écran (`35.4%` vs `58.4%` au centre)**, là où `Qwen3-VL` tient `68.1%`.
3. **03 · Surgical Post-Training (`+3.4 pts -> 62.5%`)** :
   - **On-Policy Distillation (OPD)** depuis `Holo4-27B` (même famille Qwen3.5).
   - **`QK-Restore 75%`** : restaure 75 % des poids Q/K d'origine pour préserver la géométrie d'attention et empêcher la dérive des clés JSON.
   - **6-Domain Jedi + Top-Bar Roll Soup** : `OSWorld-G` monte à **`58.3%`** en 1-pass (`61.5%` adaptatif), entraîné localement sur Mac M5.
4. **04 · Pure `0.8B` Self-Cascade (`+1.1 pts -> 63.57%`, `#1 <= 1B`)** :
   - Routage OOF 5-fold unseen-app entre vues spécialisées `0.8B` uniquement (aucun modèle `> 1B`).
   - Coupe les régressions de `53` à **`32`** (`+234 / -32`, ratio **`7.3×`**), `OSWorld-G` à **`62.55%`**, plafond oracle **`75.3%`**.

#### Ablations négatives honnêtes (ce qui a échoué — crédibilité scientifique)
- **Full SFT naïf (sans `QK-Restore`)** : **`-14.9 pts`** (casse la géométrie d'attention DeltaNet et les clés JSON).
- **Pass-1 Toolbar Carving (`sspro200`)** : **`-7.5 pts`** (`66.0% -> 58.5%` ; le recadrage agressif en passe 1 détruit le contexte global).
- **Override Frozen Dual-Head (`OSWorld-G`)** : **`-1.5 pts`** (`59.6% -> 58.1%`, `+8 / -15` ; la tête gelée dégrade les prédictions sans dégel vision-vers-tête).

#### Ce qui n'est PAS encore optimisé (Next Milestone v2 · `V5-ULTRA` en attente d'A100/H100 dédié)
- **Icônes (`41.6%`) vs Texte (`77.2%`)** et **Creative (`54.8%`)** : cible directe du méga-corpus 60K rééquilibré icônes (`Jedi + UGround + AgentNet VM`).
- **2-Step Self-Zoom RLVR** (`RLOO-GRPO`, `G = 12..16` à `1920px`) : pour viser la parité `Holo3.1-4B` (`66.5%` ScreenSpot-Pro / `73.1%` OSWorld-G).
- **Benchmarks non encore optimisés** : `Showdown`, **VMs `OSWorld` multi-step live** (SDK `Agent S2` prêt dans `sdk/holo_grounder.py`), et **Ring-Verifier 4K v4** pour passer seul `#1` mondial (`> 86%` sur `HoloCascade`).

---

## 4. Données réelles des 6 clips 4K (Vidéo démo Base `0.8B` vs Notre `0.8B`)

Toutes les captures proviennent du split officiel `ScreenSpot-Pro` (`full_sspro_08b_baseline` vs `full_sspro_v2opd27_qk75_zc`) :

| # | App | ID | Prompt exact | Chemin image (relatif au repo) | Erreur Base `0.8B` | Erreur Notre `0.8B` |
|---:|---|---|---|---|---:|---:|
| 1 | **Adobe Photoshop** | `photoshop_windows_21` | `"add new layer"` | `data/raw/screenspot_pro/images/photoshop_windows/screenshot_2024-12-05_11-58-50.png` | `2 769.1 px` (`MISS`) | **`0.2 px` (`HIT`)** |
| 2 | **AutoCAD** | `autocad_windows_12` | `"lock the foundation layer"` | `data/raw/screenspot_pro/images/autocad_windows/screenshot_2024-12-05_09-40-57.png` | `486.9 px` (`MISS`) | **`0.4 px` (`HIT`)** |
| 3 | **VS Code** | `vscode_macos_17` | `"Preview the markdown file."` | `data/raw/screenspot_pro/images/vscode_mac/screenshot_2024-10-23_19-07-38.png` | `2 166.0 px` (`MISS`) | **`1.7 px` (`HIT`)** |
| 4 | **DaVinci Resolve** | `davinci_macos_43` | `"snapping"` | `data/raw/screenspot_pro/images/davinci_mac/screenshot_2024-12-01_19-58-00.png` | `1 714.5 px` (`MISS`) | **`1.7 px` (`HIT`)** |
| 5 | **Blender 3D** | `blender_windows_50` | `"create a new texture file"` | `data/raw/screenspot_pro/images/blender_windows/screenshot_2024-11-28_15-25-36.png` | `1 150.0 px` (`MISS`) | **`6.5 px` (`HIT`)** |
| 6 | **Android Studio** | `android_studio_macos_59` | `"search information of project in android studio"` | `data/raw/screenspot_pro/images/android_studio_mac/screenshot_2024-11-05_16-04-38.png` | `1 494.3 px` (`MISS`) | **`3.0 px` (`HIT`)** |

---

## 5. Thread X validé (`5/5 PASS` sur `check-tweet` v5, `voice_gate_v5 == 1.0`, `p_human` moyen `0.700`)

- **Tweet 1 (`256 chars`, attacher la vidéo démo 1080p)** :
  > We just pushed @hcompany_ai Holo-3.1-0.8B from 50.8% to 63.57% (1005/1581) on ScreenSpot-Pro and 51.3% to 62.55% on OSWorld-G, taking #1 worldwide <=1B and beating 72B VLMs. Sharing v1 with a side-by-side 4K demo while pushing closer to Holo3.1-4B (66.5%).
- **Tweet 2 (`277 chars`, attacher Planche 1)** :
  > Half the gain needed zero retraining. Wrapping the base 0.8B in an adaptive zoom loop (~2.5 passes), soft-digit decoding, and cyclic top-bar rolling adds +8.3 pts on 4K screens out of the box. As these harnesses commoditize, tiny sub-1B models get weirdly good on weak laptops.
- **Tweet 3 (`257 chars`, attacher Planche 2)** :
  > Breaking down the gains: CAD jumps +22.2 pts (38.3% to 60.5%), Scientific +13.8 pts, and tiny targets +14.9 pts, with 234 wins vs only 32 regressions (7.3x ratio). In our misses, GatedDeltaNet dropped 23 pts in the top 12% bar until QK-Restore 75% fixed it.
- **Tweet 4 (`258 chars`, attacher Planche 3)** :
  > Also tested cross-family routing (HoloCascade): pairing Holo4-27B native 4K (74.1%, Qwen3.5) with Qwen3-VL models (KV-Ground-8B, Indeed-UI-32B, GUI-Owl-32B) via a strict unseen-app 5-fold arbiter hits 85.71% (1355/1581) on ScreenSpot-Pro, tying GAMA-Cascade.
- **Tweet 5 (`258 chars`, attacher Planche 4 ou texte seul)** :
  > Upfront on what is NOT optimized yet: Icons (41.6%) still lag Text (77.2%), Showdown, live OSWorld VMs, and a 60K RLVR pass (lining up A100/H100 next). Still early, but @hcompany_ai really nailed how lightweight and hackable Holo-3.1-0.8B and Holo4-27B feel.
- **Reply 6 (lien uniquement, posté juste sous le Tweet 5)** :
  > Code, raw benchmark logs, and v2 V5-ULTRA pipeline: https://github.com/Solfanbtc/holo-optimise
- **Reply 7 (`237 chars`, remerciements et tags, sous la Reply 6)** :
  > Built on open weights from the Holo team: thank you @tonywu_71 @BelvezeJules @M_L_Richter @antonio_loison @EmrickSini. And @plcedoz @hparams @AxelMoyal, who led Holo3.1 post-training, and @laurentsifre, who started Holo. cc @GautierCloix

---

## 6. Chemins locaux & Drive des assets et sources brutes

- **Repo local** : `/Users/paul/Downloads/Holo-optimise`
- **Script planches actuel** : `/Users/paul/Downloads/Holo-optimise/analysis/export_frontier_showcase.py`
- **Script vidéo démo actuel** : `/Users/paul/Downloads/Holo-optimise/analysis/render_demo_video.py`
- **Vidéo 1080p générée (`3.38 Mo`)** : `/Users/paul/Downloads/Holo-optimise/site/exports/v1_frontier/demo_base_vs_ours_08b.mp4`
- **Rapports & prédictions brutes sur Drive** (`Mon Drive/holo-optimise-runs/`) :
  - `pure_08b_cascade_latest/pure_08b_cascade_report.json` & `pure_08b_cascade_predictions.jsonl`
  - `holo_cascade_world_no1_latest/dual_4k_arbiter_report.json`
  - `full_sspro_08b_baseline/predictions.jsonl`
  - `full_sspro_v2opd27_qk75_zc/predictions.jsonl`
- **Run en cours sur Mac M5** (`runs/live_m5_push_to_4b.log`) : `V4-Jedi-Soup` (`fast_adaptive + deltanet-roll`) sur les `Top-400` écrans durs OOF — si le score `63.57%` monte encore à la fin du run, il suffira de mettre à jour le chiffre pur `0.8B` depuis `pure_08b_cascade_report.json`.

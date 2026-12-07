# Master Brief Visuel & Narratif — Vitesse, Empreinte `1.6 Go`, Preuves & Direction Artistique

Document de synthèse à fusionner avec le brief design de Claude avant le lancement du premier raid X / LinkedIn.
**100 % des chiffres ci-dessous sont vérifiés sur les rapports bruts (`report.json` et `proof/*.jsonl`).**

---

## 1. Les 4 piliers visuels à faire passer en 3 secondes

Un lecteur (chercheur H Company ou builder ML) doit comprendre **quatre chocs visuels immédiats** :

1. **Choc n° 1 — Qualité vs Taille (`#1` mondial `<= 1B`)** :
   - Un modèle **`0.8B` (`1.6 Go` bf16)** atteint **`63.57%` (`1 005 / 1 581`)** sur `ScreenSpot-Pro` 4K et **`62.55%` (`294 / 470`)** sur `OSWorld-G`.
   - Il bat **`Holo1.5-72B` (`63.25%`)**, **`UI-Venus-72B` (`61.86%`)**, **`UI-TARS-1.5` (`61.61%`)**, **`Qwen2.5-VL-72B` (`53.32%`)** et **`HuzzleWorld-1B` (`63.50%`)** — tout en étant **`90×` plus petit** que les `72B` et **`5×` plus petit** que `Holo3.1-4B` (`66.5%`, dont `76 %` de l'écart est déjà comblé).
2. **Choc n° 2 — Vitesse, coût & informatique locale (le gros levier que tout le monde sous-estime)** :
   - **Empreinte mémoire** : **`1.6 Go`** en bf16 (`0.8B`) vs `8 Go` (`4B`, `5×`) vs `64 Go` (`32B`, `40×`) vs **`144 Go` (`72B`, `90×`, 2× H100/A100-80Go obligatoires)**.
   - **Latence réelle mesurée (1-pass `0.8B`, GPU standard `$0.45/h`)** :
     - `WebClick` (`80.8%`) : **`213 ms` / clic** → **`$0.027` pour 1 000 actions** (~**`37 000` clics pour `1 $`**)
     - `GroundUI-1K` (`83.3%`) : **`237 ms` médiane** → **`$0.053` pour 1 000 actions**
     - `OSWorld-G` (`58.3%` 1-pass) : **`309 ms` moyenne** → **`$0.039` pour 1 000 actions** (~**`25 800` clics pour `1 $`**)
     - `ScreenSpot-v2` (`91.2%`) : **`503 ms` moyenne** → **`$0.063` pour 1 000 actions**
     - `ScreenSpot-Pro 4K` : **`676 ms` médiane** en 1-pass (`~132 ms` sur A100 avec kernels CUDA), **`2.13 s` médiane** en zoom multi-pass (`$0.37` / 1 000 clics 4K).
   - **Efficience du harnais** :
     - **`Fast-Adaptive Zoom`** : **`2.4–2.5` passes moyennes** (`1.8×` moins de passes qu'un zoom 4-quadrants `4.29` passes, tout en gagnant `+3.8 pts` sur OSWorld-G).
     - **`Soft-Digit Expected-Value Decoding`** : **`0 ms` de surcoût**.
     - **Kernels `GatedDeltaNet` (`flash-linear-attention` + `causal-conv1d`)** : jusqu'à **`5×` d'accélération** sur GPU NVIDIA par rapport au fallback PyTorch.
     - **Tourne 100 % en local** sur un simple MacBook Apple Silicon (M5) ou un Colab T4 gratuit.
3. **Choc n° 3 — Rigueur d'ingénierie & transparence (zéro ambiguïté)** :
   - **Gains écrasants sur chaque segment** : **`+234` gains / `-32` régressions (`7.3×` plus de gains que de pertes)**, `CAD +22.2 pts`, `Micro <0.05% +14.9 pts`, `Icons +14.2 pts`, `p = 4.19e-39`.
   - **Preuve auditable en 0,2 s** : `python3 proof/verify_scores.py` (stdlib pure) recalcule tous les `1 581` hits depuis les coordonnées `(pred_x, pred_y)`.
   - **Expériences rejetées (ABSENTES du modèle final)** : bien formuler **`REJECTED EXPERIMENTS (NOT IN FINAL MODEL)`** pour les ablations négatives (`SFT naïf sans QK-Restore : -14.9 pts`, `Toolbar carving passe 1 : -7.5 pts`, `Frozen dual-head : -1.49 pts`) afin qu'aucun lecteur ne les confonde avec des pertes actuelles !
   - **Diagnostic original `GatedDeltaNet`** : chute de **`-22.3 pts`** dans les `12 %` supérieurs de l'écran (`35.4%` vs `57.7%` au centre), corrigée par `Cyclic Top-Bar Roll`.
4. **Choc n° 4 — Le plafond système (`HoloCascade` ex-aequo `#1` mondial à `85.71%`)** :
   - En combinant `Hcompany/Holo4-27B` (Qwen3.5 4K natif, `74.1%`) + `Qwen3-VL` (`Indeed-32B`, `KV-8B`, `Owl-32B`) en 5-fold unseen-app OOF : **`85.71%` (`1 355 / 1 581`)**, ex-aequo `#1` mondial (`GAMA-Cascade`), `+7.22 pts` devant `Holo2-235B`, `> 82%` sur chaque domaine (`Office 92.7%`).

---

## 2. Architecture visuelle recommandée (5 visuels ultra-cohérents pour le raid)

Direction artistique de Paul : **blanc très clair / galerie (`#FFFFFF`), ultra-sobre, style frontier AI labs (Anthropic / Thinking Machines / Distill / Stripe Press), zéro fond noir, zéro fond gris terne, zéro violet, zéro emoji**.

| Asset | Rôle dans le thread | Message visuel instantané | Éléments visuels clés |
|---|---|---|---|
| **0. Vidéo Démo 1080p** (Tweet 1) | Arrêter le scroll + preuve visuelle réelle | « Base `0.8B` rate de `2 769 px`, notre `0.8B` clique à `0.2 px` » | Split-screen sur 6 vraies apps 4K (`Photoshop`, `AutoCAD`, `VS Code`, `DaVinci`, `Blender`, `Android Studio`) + loupe `3.5×` + Benchmark Race Finale animé (à décliner éventuellement en version claire si tu veux un raccord 100 % blanc avec les planches). |
| **1. Planche 1 — Leaderboard Vertical + Efficiency Frontier** (Tweet 2) | Montrer que `0.8B` domine les `72B` | Bâtons verticaux ascendants + zone dominée `2× à 90×` plus gros | **Colonnes verticales** (Claude `17.1%` → `Ours 0.8B 63.57% #1 <= 1B` → `Holo3.1-4B 66.5%`), **logos vectoriels** sous chaque colonne ; panneau droit **Pareto Taille vs Accuracy** ultra-limpide avec zone dominée par `0.8B`. |
| **2. Planche 2 — Vitesse, Empreinte & Coût (`1.6 Go` · `213–340 ms` · `$0.03 / 1 000` clics)** (Tweet 2 ou 3) | **NOUVELLE PLANCHE CLÉ** — rendre la vitesse et le rapport coût/taille spectaculaires | « `90×` plus léger, `~30 000` clics pour `1 $`, tourne sur un laptop » | 3 modules ultra-sobres : **(A) Empreinte VRAM** (`1.6 Go` vs `8 Go` vs `64 Go` vs `144 Go`), **(B) Latence & coût mesurés par benchmark** (`213 ms / $0.027` WebClick, `309 ms / $0.039` OSWorld-G, `503 ms / $0.063` SS-v2, `676 ms` SS-Pro 4K), **(C) Efficience Harnais** (`Fast-Adaptive 2.4–2.5 passes` = `1.8×` moins de passes que Zoom-Quad + `5×` speedup kernels CUDA GatedDeltaNet + `0 ms` Soft-Digit). |
| **3. Planche 3 — Audit Segment par Segment + Écart vers `4B`** (Tweet 3) | Prouver que les gains sont partout (`7.3× W/L`) et montrer la route vers `4B` | « `+22.2 pts` CAD, `+234 / -32`, seulement `2.9 pts` de `Holo3.1-4B` » | Graphique **Cleveland Dumbbell** (`Base ○━━━● Ours`) sur les 9 segments + barres comparatives `ScreenSpot-Pro` & `OSWorld-G` face à la fiche H Company `0.8B` vs `4B` + bandeau ambre transparent sur les écarts restants (`Icons 41.6%`, `OSWorld-G`, `Showdown`). |
| **4. Planche 4 — `HoloCascade` (`85.71%` Tied `#1`) + Architecture Harnais & Expériences Rejetées** (Tweet 4 & 5) | Crédibilité chercheur maximale : plafond mondial + ouverture du capot | « Cross-family `Qwen3.5 + Qwen3-VL` = `#1` mondial ; voilà exactement comment on l'a construit et ce qu'on a rejeté » | Soit 2 planches dédiées (Planche 4 = `HoloCascade` Top-10 + Synergie `Qwen3.5 + Qwen3-VL` + Domaines ; Planche 5 = Blueprint `01 -> 04` + bloc clairement intitulé **`REJECTED EXPERIMENTS — NOT IN FINAL MODEL`** + feuille de route `V5-ULTRA` 60K). |

---

## 3. Ce qui est prêt à être fusionné avec le brief de Claude

Quand tu me donnes le brief design que Claude t'a préparé, on aligne en une passe :
1. Le **nombre exact de planches** (4 ou 5 avec la planche dédiée **Vitesse / Empreinte `1.6 Go` / Coût `$0.03 / 1k` clics**).
2. La **cohérence 100 % des libellés** (notamment **`REJECTED EXPERIMENTS (NOT IN FINAL MODEL)`** et les chiffres vitesse/VRAM vérifiés).
3. La **mise à jour automatique du score pur `0.8B`** dès que le run Mac M5 (`task-5446`) termine vers `18h00`.
4. Le **passage en public propre du repo** (avec `PR #5` : `proof/verify_scores.py`, `scripts/try_on_screenshot.py`, `notebooks/try_holo_harness_colab.ipynb` et le `README.md` final).

# Guide Étape par Étape — Publier le Post X (`Holo-3.1-0.8B` v1)

Tous les médias sont déjà numérotés dans l'ordre dans un seul dossier Google Drive :
**`Mon Drive/Livrables/Twitter/2026-12-07-holo-final-launch-ready/`**

Lien unique public (poids `1.6 Go` + Model Card + `proof/verify_scores.py` + Colab T4 gratuit) :
**`https://huggingface.co/Solfanbtc/Holo-3.1-0.8B-v1`**

---

## Avant de commencer : Thread X ou X Article ?

- **Pour ce premier raid v1 (recommandé ce soir) : Thread classique (7 tweets + Réponse 8 lien HF).**
  - Pourquoi : la vidéo démo 4K en autoplay sur le Tweet 1 + les 5 planches « serif bleu » (1 idée par image) donnent nettement plus de portée organique, de bookmarks et de RT dans le feed qu'un X Article (qui oblige à cliquer pour ouvrir).
- **Si tu préfères un X Article (ou pour le raid v2 `V5-ULTRA` cette semaine)** : une version structurée prête à coller dans X Articles est fournie en **Partie B** en bas de ce document.

---

## Partie A — Checklist de publication du Thread X (3 minutes chrono)

> **Règle d'or X** : ne mets **AUCUN lien** dans les Tweets 1 à 7 (l'algorithme réduit le reach des tweets contenant un lien externe). Le lien HuggingFace va **uniquement en Réponse 8**, postée juste sous le Tweet 7.

---

### Étape 1 — Tweet 1 (Accroche + Vidéo démo 4K)
- **Média à joindre** : `01_demo_base_vs_ours_08b.mp4` (`1.33 Mo`, 25,8 s, 1080p 30 fps, côte à côte épuré)
- **Texte à copier-coller** (`243 chars` · `check-tweet PASS`, `p_human = 0.805`) :

```text
Spent ~$150 on GPUs and a few nights on my Mac M5 trying to see how far a 0.8B model can actually go on 4K UIs. @hcompany_ai Holo-3.1-0.8B went from 50.8% to 63.57% on ScreenSpot-Pro (#1 <=1B, ahead of every 72B model) and 62.55% on OSWorld-G.
```

---

### Étape 2 — Tweet 2 (Harnais zéro-retrain + Planche 1)
- **Média à joindre** : `02_min-serif@2x.png` (*0.8B, ahead of every 72B model.*)
- **Texte à copier-coller** (`277 chars` · `check-tweet PASS`, `p_human = 0.599`) :

```text
Half the gain needed zero retraining. Wrapping the base 0.8B in an adaptive zoom loop (~2.5 passes), soft-digit decoding, and cyclic top-bar rolling adds +8.3 pts on 4K screens out of the box. As these harnesses commoditize, tiny sub-1B models get weirdly good on weak laptops.
```

---

### Étape 3 — Tweet 3 (Audit par segment + Diagnostic GatedDeltaNet + Planche 2)
- **Média à joindre** : `03_serif-plate-2@2x.png` (*Biggest gains on the hardest screens.*)
- **Texte à copier-coller** (`256 chars` · `check-tweet PASS`, `p_human = 0.613`) :

```text
Breaking down the gains: CAD jumps +22.2 pts (38.3% to 60.5%), Scientific +13.8 pts, and tiny targets +14.9 pts, with 234 wins vs only 32 regressions (7.3x ratio). In my misses, GatedDeltaNet dropped 23 pts in the top 12% bar until QK-Restore 75% fixed it.
```

---

### Étape 4 — Tweet 4 (HoloCascade ex-aequo `#1` mondial + Planche 3)
- **Média à joindre** : `04_serif-plate-3@2x.png` (*HoloCascade ties #1, on unseen apps.*)
- **Texte à copier-coller** (`258 chars` · `check-tweet PASS`, `p_human = 0.898`) :

```text
Also tested cross-family routing (HoloCascade): pairing Holo4-27B native 4K (74.1%, Qwen3.5) with Qwen3-VL models (KV-Ground-8B, Indeed-UI-32B, GUI-Owl-32B) via a strict unseen-app 5-fold arbiter hits 85.71% (1355/1581) on ScreenSpot-Pro, tying GAMA-Cascade.
```

---

### Étape 5 — Tweet 5 (À compute égal + empreinte `1.6 Go` + Planche 5)
- **Média à joindre** : `05_serif-plate-5@2x.png` (*At equal compute, ahead of the base.*)
- **Texte à copier-coller** (`247 chars` · `check-tweet PASS`, `p_human = 0.826`) :

```text
It is not just throwing more passes at the problem either. At equal compute (same 3-pass zoom harness, ~2.97s per 4K click), my fine-tuned 0.8B beats the base by +2.7 pts (61.8% vs 59.1%), and the whole model still fits in 1.6 GB bf16 on a laptop.
```

---

### Étape 6 — Tweet 6 (Histoire `$150` + Mac M5 + Planche 4)
- **Média à joindre** : `06_serif-plate-4@2x.png` (*Four steps, one 0.8B model.* + *What failed*)
- **Texte à copier-coller** (`222 chars` · `check-tweet PASS`, `p_human = 0.863`) :

```text
Did all of this on about $150 of A100/H100 compute and my Mac M5 at home. When a model is 0.8B, you can test an idea in an hour, look at the actual failed screenshots, throw away what hurts, and run again the same evening.
```

---

### Étape 7 — Tweet 7 (Transparence v1 / pas encore optimisé + clin d'œil H Company)
- **Média** : aucun (clôture sobre)
- **Texte à copier-coller** (`258 chars`, cc retiré le 7 déc. ; `check-tweet PASS` obtenu sur la version précédente, `p_human = 0.633`) :

```text
Upfront on what is NOT optimized yet: Icons (41.6%) still lag Text (77.2%), Showdown, live OSWorld VMs, and a 60K RLVR pass (lining up A100/H100 next). Still early, but @hcompany_ai really nailed how lightweight and hackable Holo-3.1-0.8B and Holo4-27B feel.
```

---

### Étape 8 — Réponse 8 (Lien unique HuggingFace — poster juste après le Tweet 7)
- **Média** : aucun
- **Texte à copier-coller** :

```text
Weights (1.6 GB bf16, Apache-2.0), raw 1,581-screen predictions + zero-dependency verifier (python3 proof/verify_scores.py), and free Colab T4 demo:
https://huggingface.co/Solfanbtc/Holo-3.1-0.8B-v1
```

---

### Étape 9 — Réponse 9 (Remerciements et tags de l'équipe Holo, poster juste sous la Réponse 8)
- **Média** : aucun
- **Texte à copier-coller** (`237 chars`) :

```text
Built on open weights from the Holo team: thank you @tonywu_71 @BelvezeJules @M_L_Richter @antonio_loison @EmrickSini. And @plcedoz @hparams @AxelMoyal, who led Holo3.1 post-training, and @laurentsifre, who started Holo. cc @GautierCloix
```

- Tous les comptes ont été vérifiés sur X le 7 déc. 2026 (bio ou contexte). Les tags sont dans une réponse à part pour ne pas manger les caractères des tweets principaux.
- Ne pas ajouter `@charlesakantor` (ex-CEO) à côté de `@GautierCloix`.
- Après publication : envoyer le lien du thread en message privé à `@emmanuelleff` (communication de H Company), plutôt que de la taguer.

---

## Partie B — Alternative : Structure prête si tu préfères un X Article (ou pour la v2)

Si tu veux publier un **X Article** à la place (ou en complément cette semaine) :
1. **Titre de l'Article** : `How I pushed a 1.6 GB model past every 72B VLM on 4K UI grounding (~$150 of compute)`
2. **Image de couverture** : `02_min-serif@2x.png`
3. **Plan exact des sections** :
   - **Intro** : Tweet 1 + intégrer la vidéo `01_demo_base_vs_ours_08b.mp4`
   - **1. Half the gain took zero retraining (and why harnesses will commoditize)** : Tweet 2 + `05_serif-plate-5@2x.png` (expliquer zoom adaptatif `~2.5` passes, soft-digit `0 ms`, cyclic top-bar roll)
   - **2. Opening the hood on Qwen3.5 GatedDeltaNet** : Tweet 3 + `03_serif-plate-2@2x.png` (la chute `-22.3 pts` dans les 12 % supérieurs de l'écran, `QK-Restore 75%`, ratio `7.3×` `+234 / -32`)
   - **3. Four steps and what failed** : Tweet 6 + `06_serif-plate-4@2x.png` (récit `$150` A100/H100 + Mac M5, et pourquoi les expériences rejetées `-14.9`, `-7.5`, `-1.5` ont été écartées)
   - **4. Bonus: Cross-family HoloCascade ties #1 worldwide (85.71%)** : Tweet 4 + `04_serif-plate-3@2x.png`
   - **5. What is NOT optimized yet + verify every click yourself** : Tweet 7 + lien `https://huggingface.co/Solfanbtc/Holo-3.1-0.8B-v1` + commande `python3 proof/verify_scores.py`
4. **Tweet de partage de l'Article** : poste le **Tweet 1** avec la **vidéo `01_demo_base_vs_ours_08b.mp4`** en pièce jointe, puis mets le lien de l'Article + HuggingFace juste en réponse !

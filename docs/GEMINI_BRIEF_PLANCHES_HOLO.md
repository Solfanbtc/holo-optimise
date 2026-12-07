# Brief complet pour Gemini : refaire les 5 planches benchmark Holo-optimise et le thread X

Document autonome. Tout ce qu'il faut pour refaire les visuels est ici : le contexte, la direction artistique validée, les spécifications au pixel près, toutes les données vérifiées, les logos, les pièges à éviter, le texte du thread X et, en annexe, le code source HTML/SVG des planches validées.

Dernière mise à jour : 7 décembre 2026. Dépôt : `https://github.com/Solfanbtc/holo-optimise`, branche `design/benchmark-options` (PR #4).

---

## 0. Consigne à donner à Gemini (à copier-coller avec ce document)

> Tu es directeur artistique et data designer. Tu dois produire 5 images PNG de benchmark pour un thread X (Twitter), au format 16:9, 3200 x 1800 px (canvas logique 1600 x 900 rendu à 2x), fond blanc.
>
> Suis ce document à la lettre :
> 1. Respecte la direction artistique de la section 2 (« serif bleu ») sans la réinterpréter : fond blanc pur, une seule couleur d'accent (bleu outremer `#1E3FD8`) réservée à notre modèle, titres en Newsreader, tout le reste en Geist.
> 2. Utilise uniquement les chiffres des sections 4 à 7. N'arrondis pas autrement qu'indiqué. N'invente aucun chiffre, aucun modèle, aucune affiliation.
> 3. Respecte la liste des interdits de la section 3.
> 4. Les logos sont décrits section 8 : utilise les logos officiels, dans leurs couleurs officielles, sauf exception notée.
> 5. Le code source HTML/SVG de l'annexe A produit exactement les planches validées : tu peux t'en servir comme référence de mise en page ou le faire évoluer, mais toute amélioration doit rester dans les règles de ce document.
> 6. Avant de livrer, passe la checklist de la section 11.
>
> Les textes visibles sur les planches sont en anglais (public X international). Les explications de ce document sont en français.

---

## 1. Contexte

- **Auteur** : Paul Roulleau. Projet open source `holo-optimise`.
- **Sujet** : optimisation d'un très petit modèle open-weights de **H Company**, `Hcompany/Holo-3.1-0.8B` (moins de 1 milliard de paramètres, environ 1,6 Go en bf16), sur le **GUI grounding** : à partir d'une capture d'écran et d'une instruction (« add new layer »), le modèle doit donner le pixel exact où cliquer.
- **Benchmark principal** : **ScreenSpot-Pro**, 1 581 captures d'écran professionnelles en 4K (23 applications, 3 systèmes d'exploitation : CAD, création, développement, bureautique, scientifique, OS). Un point compte si le clic tombe dans la boîte de la cible.
- **Deux résultats** :
  1. **Notre 0.8B pur** passe de 50,79 % à **63,57 %** sur ScreenSpot-Pro : **#1 mondial des modèles de 1B ou moins**, devant tous les modèles 72B publiés.
  2. **HoloCascade** (Holo4-27B de H Company + spécialistes Qwen3-VL, arbitre entraîné sur des applications jamais vues) atteint **85,71 %** : **ex-aequo #1 mondial**.
- **Objectif de communication** :
  - Publier un point d'étape v1 sur X (thread de 5 tweets + 1 réponse avec le lien GitHub), une planche par tweet.
  - Mettre en valeur H Company (`@hcompany_ai` et l'équipe Holo, voir la réponse 7 du thread) sans rien leur demander : montrer à quel point leurs modèles sont légers et « hackables ».
  - Transparence scientifique : montrer les échecs (ablations négatives) et ce qui n'est pas encore optimisé.

---

## 2. Direction artistique validée : « serif bleu »

C'est la seule direction validée par Paul après une douzaine d'essais (voir section 10 pour ce qui a été rejeté et pourquoi). Elle s'inspire des pages de lancement des labos d'IA (OpenAI, Anthropic) : peu de texte, une idée par image, une seule couleur.

### 2.1 Principes

- **Une idée par planche**, dite dans un titre d'une seule ligne.
- **Très peu de texte** : un sur-titre gris, un titre, les barres avec leur valeur, deux lignes de libellé sous chaque barre, une ligne de source en bas. Pas de sous-titre, pas d'encadré, pas de légende sauf nécessité (Planche 2).
- **Une seule couleur d'accent** : le bleu outremer `#1E3FD8`, réservé à notre modèle (Ours / HoloCascade). Tous les autres modèles sont en barres très claires `#E9EDF5`.
- **Barres verticales**, axe implicite qui part de **zéro** (pas d'axe tronqué, pas de grille, pas d'axe Y dessiné).
- **Logos officiels** des labos sous chaque barre, en couleurs officielles.

### 2.2 Couleurs (jetons exacts)

| Rôle | Hex |
|---|---|
| Fond | `#FFFFFF` |
| Encre (titres, noms de modèles) | `#111318` |
| Texte secondaire (sur-titre, valeurs des autres modèles, tailles) | `#8A8F98` |
| Texte très discret (ligne de source) | `#B3B7BE` |
| Barres des autres modèles | `#E9EDF5` |
| Accent unique, notre modèle | `#1E3FD8` |
| Étapes intermédiaires (Planche 4) | `#1E3FD8` à 55 % d'opacité |
| Contours et filets (cible Planche 4, connecteurs, ligne zéro) | `#C9CFDA` |
| Séparateur vertical (Planche 2) | `#E4E7EC` |
| Contour pastille à initiales | `#D5D9E0` |
| Échecs, barres (Planche 4 uniquement) | `#F3D9D3` |
| Échecs, valeurs (Planche 4 uniquement) | `#B5402A` |

### 2.3 Typographie

- **Titre** : **Newsreader** (Google Fonts), graisse 400, 58 px, interlettrage -1 px. Une seule ligne, se termine par un point.
- **Tout le reste** : **Geist** (Google Fonts, police de Vercel), graisses 400, 500 et 600.
- Tailles (canvas logique 1600 x 900) :
  - sur-titre : Geist 500, 17 px, `#8A8F98` ;
  - valeur au-dessus des barres : Geist 400, 12 à 13,5 px, `#8A8F98` ; pour notre modèle Geist 600, 17 px, `#1E3FD8` ;
  - nom du modèle sous la barre : Geist 400, 12,5 à 13 px, `#111318` ; pour notre modèle Geist 600, `#1E3FD8` ;
  - deuxième ligne (taille ou précision) : Geist 400, 12 px, `#8A8F98` ;
  - ligne de source : Geist 400, 11,5 px, `#B3B7BE`.
- Pas d'italique, pas de capitales espacées, pas de police monospace.

### 2.4 Grille commune aux 4 planches

- Canvas logique **1600 x 900**, exporté à **2x** (3200 x 1800 PNG).
- Marge gauche et droite : **96 px** (zone utile de x = 96 à x = 1504).
- Sur-titre : ligne de base à **y = 104**.
- Titre : ligne de base à **y = 168**.
- Graphique : ligne zéro des barres à **y = 726**, haut de l'échelle à **y = 262**.
- Sous chaque barre : logo centré à **y = 754** (boîte 52 x 26 px, image contenue sans déformation), nom à **y = 790**, deuxième ligne à **y = 809**.
- Valeur : 12 px au-dessus du haut de la barre, centrée.
- Ligne de source : ligne de base à **y = 852**.
- Barres sans coins arrondis.

### 2.5 Marque de notre modèle

Nous n'avons pas de logo officiel. Marque sobre : un disque plein `#1E3FD8` de rayon 12 px avec un disque blanc de rayon 4,8 px au centre (un anneau épais).

---

## 3. Interdits absolus

- Fond noir, mode sombre, fond gris ou beige uniforme.
- **Aucun violet ou pourpre**, nulle part (logos compris : un logo officiel violet passe en niveaux de gris).
- Aucun emoji.
- Plusieurs couleurs d'accent : une seule couleur pour notre modèle, le reste en gris-bleu très clair. Exception : logos en couleurs officielles, et le rouge terre cuite des échecs sur la Planche 4.
- Encadrés d'annotation, flèches, lignes pointillées, zones colorées « dominated by », badges.
- Axe tronqué (toutes les barres partent de zéro).
- Faux logos dessinés à la main ou imités.
- Arrondis différents des valeurs : `63.6` pour nous à côté de `63.6` pour GTA1 est trompeur. Notre score s'écrit toujours avec deux décimales (`63.57`, `85.71`).
- Tout chiffre absent de ce document.
- Si du texte français apparaît un jour : accents obligatoires.

---

## 4. Planche 1 : le 0.8B face aux autres modèles (tweet 2)

**Fichier validé** : `design/benchmark-options/min-serif@2x.png`
**Source HTML** : `design/benchmark-options/plate1-min.html?v=serif` (annexe A.1)

### Textes

- Sur-titre : `ScreenSpot-Pro`
- Titre : `0.8B, ahead of every 72B model.`
- Source : `Source: GUI-Agent/grounding-leaderboard, H Company. n = 1,581. Logos are trademarks of their owners.`

### Mise en page

- 17 barres, **triées du plus faible au plus fort, de gauche à droite**. Notre barre est la 15e (GTA1 et Holo3.1-4B sont plus haut, c'est honnête et voulu).
- Échelle : 0 à 70 % sur la hauteur 262 → 726.
- Largeur de barre : 30 px. Pas d'emplacement : (1504 - 96) / 17.
- Valeurs : une décimale pour les autres, deux décimales pour nous.

### Données (ScreenSpot-Pro, n = 1 581)

| # | Libellé sous la barre | 2e ligne | Score (%) | Logo | Labo réel |
|---:|---|---|---:|---|---|
| 1 | Claude CU | n/a | 17.10 | `claude-color.svg` | Anthropic (Claude Computer Use) |
| 2 | GPT-5 min. | n/a | 18.53 | `openai.svg` | OpenAI (GPT-5 minimal) |
| 3 | UI-TARS | 72B | 38.14 | `bytedance-color.svg` | ByteDance |
| 4 | Holo3.1 base | 0.8B | 50.79 | `hcompany.svg` | H Company (notre mesure de la base, même harnais 1-pass) |
| 5 | Qwen2.5-VL | 72B | 53.32 | `qwen-color.svg` | Alibaba Qwen |
| 6 | Holo3.1 | 0.8B | 54.30 | `hcompany.svg` | H Company (score publié par H Company) |
| 7 | GUI-Owl-1.5 | 2B | 57.80 | `alibaba-color.svg` | Alibaba (Tongyi) |
| 8 | Holo2 | 8B | 58.89 | `hcompany.svg` | H Company |
| 9 | Seed-1.5-VL | 20B | 60.91 | `bytedance-color.svg` | ByteDance Seed |
| 10 | UI-TARS-1.5 | 7B | 61.61 | `bytedance-color.svg` | ByteDance |
| 11 | UI-Venus | 72B | 61.86 | `antgroup-color.svg` | Ant Group |
| 12 | KV-Ground | 4B | 63.19 | `vocaela.webp` | Kingsware et Vocaela AI |
| 13 | Holo1.5 | 72B | 63.25 | `hcompany.svg` | H Company |
| 14 | HuzzleWorld | 1B | 63.50 | `huzzle-favicon.png` | Huzzle Labs (HuzzleWorld-1B Zoom In) |
| **15** | **Ours** | **0.8B** | **63.57** | marque bleue (2.5) | Ce travail, sur les poids H Company |
| 16 | GTA1 | 32B | 63.63 | `salesforce-color.svg` | **Salesforce AI Research** |
| 17 | Holo3.1 | 4B | 66.50 | `hcompany.svg` | H Company (score publié par H Company) |

Notre résultat en détail : 1 005 / 1 581, IC95 [61,16 %, 65,90 %], +12,78 pts par rapport à la base (50,79 %), McNemar +234 / -32 (ratio 7,3x), p = 4,19e-39, protocole strict 5-fold GroupKFold sur applications jamais vues (« unseen-app OOF »).

---

## 5. Planche 2 : gains par segment (tweet 3)

**Fichier validé** : `design/benchmark-options/serif-plate-2@2x.png`
**Source HTML** : `design/benchmark-options/plates-serif.html?p=2` (annexe A.2, fonction `plate2`)

### Textes

- Sur-titre : `ScreenSpot-Pro, same 0.8B before and after`
- Titre : `Biggest gains on the hardest screens.`
- Légende (en haut à droite, alignée sur le sur-titre) : carré 12 px `#E9EDF5` + `Base 0.8B` à x = 1290 ; carré 12 px `#1E3FD8` + `Ours 0.8B` à x = 1412. Geist 14 px.
- Source : `Paired on the same 1,581 screens: 234 fixed, 32 broken (McNemar p = 4.2e-39). Tiny targets: < 0.05% of screen area. Strict 5-fold unseen-app OOF.`

### Mise en page

- 10 groupes de deux barres (base en `#E9EDF5`, nous en `#1E3FD8`), barres de 30 px, 6 px d'écart.
- Échelle : 0 à 85 %.
- Le groupe « Overall » est à gauche, séparé des autres par un filet vertical `#E4E7EC`. Son libellé est en graisse 600, ses valeurs en deux décimales.
- Sous chaque groupe (pas de logo sur cette planche) : nom du segment (13 px, y = 760), puis le gain en bleu `+22.2` (Geist 600, 17 px, y = 784), puis `n = 261` (11,5 px, gris, y = 806).
- Les segments sont triés par gain décroissant après Overall.

### Données (appariées sur les mêmes 1 581 écrans)

| Libellé | Segment officiel | n | Base 0.8B (%) | Ours 0.8B (%) | Gain (pts) | Gagnés / perdus |
|---|---|---:|---:|---:|---:|---:|
| Overall | Global | 1 581 | 50.79 (803) | 63.57 (1 005) | +12.78 | +234 / -32 |
| CAD | CAD | 261 | 38.31 (100) | 60.54 (158) | +22.22 | +66 / -8 |
| Tiny targets | Micro (< 0,05 % de l'aire) | 929 | 37.03 (344) | 51.88 (482) | +14.85 | +154 / -16 |
| Icons | Icônes seules | 604 | 27.32 (165) | 41.56 (251) | +14.24 | +97 / -11 |
| Scientific | Scientific | 254 | 52.36 (133) | 66.14 (168) | +13.78 | +40 / -5 |
| Development | Development | 299 | 48.83 (146) | 61.87 (185) | +13.04 | +41 / -2 |
| Text | Texte seul | 977 | 65.30 (638) | 77.18 (754) | +11.87 | +137 / -21 |
| Office | Office | 230 | 69.57 (160) | 79.57 (183) | +10.00 | +28 / -5 |
| Creative | Creative | 341 | 45.45 (155) | 54.84 (187) | +9.38 | +37 / -5 |
| OS | OS Desktop | 196 | 55.61 (109) | 63.27 (124) | +7.65 | +22 / -7 |

Attention : « Tiny targets » (+14,9) n'est pas « Icons » (+14,2). Ne jamais écrire « micro icons ».

---

## 6. Planche 3 : HoloCascade dans le top 10 mondial (tweet 4)

**Fichier validé** : `design/benchmark-options/serif-plate-3@2x.png`
**Source HTML** : `design/benchmark-options/plates-serif.html?p=3` (annexe A.2, fonction `plate3`)

### Textes

- Sur-titre : `ScreenSpot-Pro, top 10 worldwide`
- Titre : `HoloCascade ties #1, on unseen apps.`
- Source : `HoloCascade: Holo4-27B (Qwen3.5) + Qwen3-VL specialists, arbiter trained 5-fold on unseen apps, 1,355 / 1,581. GAMA-Cascade thresholds tuned on ScreenSpot-Pro, per its authors.`

### Mise en page

- 10 barres de 44 px, triées du plus faible au plus fort, de gauche à droite. HoloCascade est la dernière, à droite.
- Échelle : 0 à 90 %.
- Toutes les valeurs en deux décimales.

### Données

| # | Nom | 2e ligne | Score (%) | Logo | Note |
|---:|---|---|---:|---|---|
| 1 | AdaZoom-GUI-4B | + Qwen3.5-397B | 76.79 | pastille à initiales `AZ` | Affiliation non publiée dans l'article (arXiv 2603.17441) : pas de logo |
| 2 | MAI-UI-32B | Tongyi Lab | 77.46 | `alibaba-color.svg` | Alibaba Tongyi Lab (arXiv 2512.22047) |
| 3 | Holo2-235B | agentic | 78.49 | `hcompany.svg` | H Company, Holo2-235B-A22B Agentic |
| 4 | KV-Ground-8B | GUI-Owl zoom | 80.52 | `vocaela.webp` | KV-Ground-GuiOwl1.5-8B-ZoomIn |
| 5 | KV-Ground-8B | + Qwen3.5 router | 80.90 | `vocaela.webp` | KV-Ground-8B + Qwen3.5-27B Router |
| 6 | Indeed-UI-8B | zoom-in | 80.96 | `indeed-color.svg` | |
| 7 | Indeed-UI-32B | best single model | 82.73 | `indeed-color.svg` | Meilleur modèle seul |
| 8 | GroundCascade | Indeed-32B + KV-8B | 85.14 | `indeed-color.svg` | Article d'Adrian Phoulady (arXiv 2611.13177) |
| 9 | GAMA-Cascade | tuned on test set | 85.71 | `gamai.png` **en niveaux de gris** | gamai-io / BH-Language-AI ; avatar officiel violet, donc passé en gris |
| **10** | **HoloCascade** | **unseen-app OOF** | **85.71** | marque bleue (2.5) | Ce travail |

HoloCascade en détail : 1 355 / 1 581, IC95 [83,89 %, 87,34 %], McNemar p = 6,72e-34 contre le meilleur modèle 32B seul (82,73 %), +2,98 pts au-dessus du meilleur modèle seul, +7,22 pts au-dessus de Holo2-235B-A22B. Composition : `Hcompany/Holo4-27B` en 4K natif (famille Qwen3.5, GatedDeltaNet hybride, 74,07 % seul) + spécialistes Qwen3-VL (`Indeed-UI-32B`, `KV-Ground-8B`, `GUI-Owl-32B`), arbitre entraîné en 5-fold sur applications jamais vues. Domaines : Office 92,66 %, Creative 86,38 %, Development 85,71 %, Scientific 85,38 %, CAD 83,57 %, OS 82,43 %.

Pourquoi « on unseen apps » : les auteurs de GAMA-Cascade écrivent eux-mêmes dans leur dépôt (`github.com/gamai-io/cua`) que leurs seuils ont été réglés sur ScreenSpot-Pro et que 85,71 % est un « best case », pas une estimation sur des applications nouvelles. HoloCascade obtient le même score avec un protocole plus strict. Rester factuel, sans ton polémique.

---

## 7. Planche 4 : les quatre étapes et ce qui a échoué (tweet 5)

**Fichier validé** : `design/benchmark-options/serif-plate-4@2x.png`
**Source HTML** : `design/benchmark-options/plates-serif.html?p=4` (annexe A.2, fonction `plate4`)

### Textes

- Sur-titre : `ScreenSpot-Pro, how the 0.8B got there`
- Titre : `Four steps, one 0.8B model.`
- Titre du panneau droit : `What failed` (Newsreader 400, 30 px, x = 1180, y = 300)
- Source : `Steps measured on ScreenSpot-Pro (n = 1,581), strict 5-fold unseen-app OOF. Holo3.1-4B as reported by H Company. Ablation deltas in points, on the benchmark named.`

### Mise en page, panneau gauche (x = 96 à 1060)

Graphique en cascade, 6 colonnes, barres de 52 px, échelle 0 à 70 %.

| Colonne | Nom | 2e ligne | De | À | Rendu | Valeur affichée |
|---|---|---|---:|---:|---|---|
| 1 | Base | Holo3.1-0.8B, 1 pass | 0 | 50.79 | barre pleine `#E9EDF5` | `50.79` gris |
| 2 | Harness | zero retraining | 50.79 | 59.10 | segment flottant bleu 55 % | `+8.3` bleu |
| 3 | Post-training | OPD + QK-Restore | 59.10 | 62.50 | segment flottant bleu 55 % | `+3.4` bleu |
| 4 | Self-cascade | 8 views, 0.8B only | 62.50 | 63.57 | segment flottant bleu 55 % | `+1.1` bleu |
| 5 | Ours | pure 0.8B | 0 | 63.57 | barre pleine `#1E3FD8` + marque bleue | `63.57` bleu 17 px |
| 6 | Holo3.1-4B | H Company, 5x larger | 0 | 66.50 | contour seul `#C9CFDA` 1,5 px + logo H Company | `66.50` gris |

Des filets horizontaux `#C9CFDA` relient le haut de chaque colonne au bas du segment suivant (colonnes 1 à 4).

Ce que recouvre chaque étape :
1. **Base (50,8 %)** : `Hcompany/Holo-3.1-0.8B` (Qwen3.5 hybride GatedDeltaNet), tourne en local sur Mac M5 ou un portable modeste (environ 132 ms par passe sur A100). 51,3 % sur OSWorld-G.
2. **Harness, +8,3 pts, zéro réentraînement** : zoom adaptatif (environ 2,5 passes en moyenne, on saute le zoom quand la log-probabilité de la passe 1 est haute) ; décodage « soft-digit » par espérance sur les logits des chiffres (0 ms de surcoût) ; « cyclic top-bar roll » qui corrige un angle mort diagnostiqué : GatedDeltaNet perd 23 pts dans les 12 % supérieurs de l'écran (35,4 % contre 58,4 % au centre), là où Qwen3-VL tient 68,1 %.
3. **Post-training, +3,4 pts** : distillation on-policy (OPD) depuis Holo4-27B ; « QK-Restore 75 % » (on restaure 75 % des poids Q/K d'origine pour préserver la géométrie d'attention) ; soupe de modèles 6 domaines Jedi + top-bar roll. OSWorld-G à 58,3 % en une passe, 61,5 % en adaptatif.
4. **Self-cascade, +1,1 pt** : routage 5-fold sur applications jamais vues entre 8 vues spécialisées, uniquement des modèles 0.8B. Régressions ramenées de 53 à 32. Plafond oracle des 8 vues : 75,27 % (1 190 / 1 581).

### Mise en page, panneau droit « What failed » (x = 1180 à 1504)

Ligne zéro `#C9CFDA` à y = 350. Trois barres de 44 px qui descendent depuis la ligne, à la même échelle de pixels que la cascade, en `#F3D9D3`. Valeur sous chaque barre en `#B5402A`, Geist 600, 14 px. Libellés alignés en dessous (y = 520, 538 et 558 pour le benchmark en gris).

| Libellé (2 lignes) | Benchmark | Delta |
|---|---|---:|
| Full SFT / no QK-Restore | OSWorld-G (51,28 % → 36,38 %, run `full_oswg_08b_wave1_fullft`) | -14.9 |
| Toolbar carving / in pass 1 | 200-screen subset (66,0 % → 58,5 %) | -7.5 |
| Frozen / dual head | OSWorld-G (59,6 % → 58,1 %, +8 / -15) | -1.5 |

Explications : le SFT complet sans QK-Restore casse la géométrie d'attention de DeltaNet et les clés JSON ; recadrer agressivement dès la passe 1 détruit le contexte global ; la tête double gelée dégrade les prédictions sans dégel vision-vers-tête.

---

## 7 bis. Planche 5 : précision selon le calcul, base contre nous (en complément du tweet 5)

**Fichier validé** : `design/benchmark-options/serif-plate-5@2x.png`
**Source HTML** : `design/benchmark-options/plates-serif.html?p=5` (annexe A.2, fonction `plate5`)

Règle de Paul : on compare **toujours au modèle de base** (Holo3.1-0.8B d'origine).

### Textes

- Sur-titre : `ScreenSpot-Pro, accuracy vs model passes per click`
- Titre : `At equal compute, ahead of the base.`
- Légende en haut à droite : `Base 0.8B` (gris `#B3B7BE`) et `Ours 0.8B` (bleu).
- Sous l'axe : `Model passes per click (log scale). More passes = more compute and more time.`
- Source : `n = 1,581. Best run per budget for each model; passes are batch-independent. At 3 passes, base 2,990 ms vs ours 2,969 ms per click (same batch of 4). Holo3.1-4B as reported by H Company.`

### Graphique

Courbes sur le ScreenSpot-Pro complet. Axe horizontal : passes du modèle par clic, en échelle logarithmique de 0,85 à 26, graduations 1, 2, 4, 8, 16. Axe vertical : 45 à 70 %, grille `#EEF0F4`. Base : ligne grise de 2 px, points creux. Nous : ligne bleue de 2,5 px, points pleins. Ligne de référence `#C9CFDA` pour Holo3.1-4B à 66,50 %.

| Modèle | Passes | Précision | Run Drive (`holo-optimise-runs/`) |
|---|---:|---:|---|
| Base | 1 | 50.79 | `full_sspro_08b_baseline` |
| Base + zoom, sans réentraînement | 2.39 | 59.46 | `full_sspro_08b_reczoom_v2` |
| Base + zoom-consistency | 3.05 | 59.14 | `full_sspro_base08b_zc` |
| Nous | 1 | 52.44 | `hcard_screenspot_pro_v3_super_1pass` |
| Nous + zoom-reground | 2.65 | 61.54 | `full_sspro_v2opd27_qk75_reground` |
| Nous + zoom-consistency | 3.05 | 61.80 | `full_sspro_v2opd27_qk75_zc` |
| Nous, routeur | 5.03 | 62.49 | `full_sspro_router_2spec_v2_base` |
| Nous, self-cascade 8 vues | 18.2 | 63.57 | `pure_08b_cascade_latest` |

- Le point clé est l'accolade à 3,05 passes : même harnais zoom-consistency, même lot de 4, même temps (2 990 ms contre 2 969 ms), et **+2,7 points** pour nous.
- 18,2 passes pour le 63,57 % : les 8 vues tournent sur chaque écran, puis un arbitre choisit. On additionne donc leurs passes moyennes : 1 + 2,39 + 3,05 + 3,05 + 2,65 + 2,74 + 2,35 + 1.
- On garde le meilleur run par budget pour chaque modèle. Les routeurs plus coûteux (6,1 à 10,1 passes, 60,5 à 62,4 %) sont moins bons et ne figurent pas sur la courbe.
- Le zoom seul fait déjà monter la base de 50,8 à 59,5 % sans réentraînement : c'est le message « les harnais se banalisent ».

### Ce qu'il ne faut pas dire

- Pas de « gain de vitesse ». Notre 0.8B a la même architecture, la même taille et le même nombre de tokens que la base : une passe prend le même temps. Les rapports où nous semblons 3 à 4 fois plus rapides comparent des lots de tailles différentes (base mesurée à 1 ou 4 écrans à la fois, nous à 8 ou 12). C'est un artefact de mesure.
- Ne jamais écrire « 4x faster », « 5x speedup » ou « 1.8x fewer passes ».
- Le 63,57 % coûte environ 18 passes : il est nettement plus lent que la base à une passe. Le gain est en précision.
- Versions rejetées de cette planche : « 1.6 GB. Cents per 1,000 clicks. » (latences de nos seuls runs et poids face aux 72B, sans la base), puis « Same speed, more right answers. » (barres appariées sur trois benchmarks, jugées moins parlantes).

---

## 8. Logos

Tous les fichiers sont dans `design/benchmark-options/logos/` du dépôt.

| Fichier | Utilisé pour | Source | Couleur |
|---|---|---|---|
| `claude-color.svg` | Claude Computer Use | Lobe Icons (`@lobehub/icons-static-svg`, via jsDelivr) | orange Claude `#D97757` |
| `anthropic.svg` | (non utilisé, alternative) | Lobe Icons | noir |
| `openai.svg` | GPT-5 minimal | Lobe Icons | noir |
| `bytedance-color.svg` | UI-TARS, UI-TARS-1.5, Seed-1.5-VL | Lobe Icons | bleus ByteDance |
| `qwen-color.svg` | Qwen2.5-VL | Lobe Icons | bleu `#082DFF` |
| `alibaba-color.svg` | GUI-Owl-1.5, MAI-UI | Lobe Icons | orange `#FF6003` |
| `antgroup-color.svg` | UI-Venus | Lobe Icons | bleus Ant Group |
| `salesforce-color.svg` | GTA1 | Simple Icons, coloré en `#00A1E0` | bleu Salesforce |
| `indeed-color.svg` | Indeed-UI, GroundCascade | Simple Icons, coloré en `#2164F3` | bleu Indeed |
| `hcompany.svg` | Holo (toutes versions) | site officiel hcompany.ai (identique au logo de leur en-tête) | ardoise `#1F2937` |
| `huzzle-favicon.png` | HuzzleWorld | favicon officiel de labs.huzzle.com | chrome gris |
| `huzzle-labs-logo.svg` | (non utilisé, logo texte trop large) | labs.huzzle.com | noir |
| `vocaela.webp` | KV-Ground | avatar Hugging Face de Vocaela AI | noir |
| `gamai.png` | GAMA-Cascade | avatar GitHub de gamai-io | **violet à l'origine : toujours afficher en niveaux de gris** |

Règles :
- Logo centré dans une boîte de 52 x 26 px, proportions conservées.
- Pas de logo inventé. Si un labo n'a pas de logo public (AdaZoom-GUI), pastille ronde de 12 px de rayon, fond blanc, contour `#D5D9E0`, initiales en Geist 600 10 px gris.
- Ligne de source : toujours `Logos are trademarks of their owners.` sur la Planche 1.

---

## 9. Faits à ne pas déformer

1. **#1 des modèles de 1B ou moins** : 63,57 % contre 63,50 % pour HuzzleWorld-1B (Zoom In). L'écart est de 0,07 pt, soit environ un écran sur 1 581, bien à l'intérieur de notre IC95 [61,16 ; 65,90]. Dire « #1 ≤ 1B » est exact, mais ne pas écrire « clearly ahead » ni « by a wide margin ». HuzzleWorld n'a pas de poids publics et ses scores sont des mesures de Huzzle Labs.
2. **« ahead of every 72B model »** : vrai pour tous les modèles 72B du leaderboard officiel (commit `b0f829d`) : Holo1.5-72B 63,25, UI-Venus-72B 61,86, GTA1-Qwen2.5VL-72B 58,44, Qwen2.5-VL-72B 53,32, UI-TARS-72B 38,14, UGround-v1-72B 34,54.
3. **Nous ne sommes pas premiers au général sur la Planche 1** : GTA1-32B (63,63) et Holo3.1-4B (66,50) sont au-dessus. Ne pas le cacher, ne pas réordonner.
4. **Holo3.1-0.8B 54,30 % et Holo3.1-4B 66,50 %** sont les chiffres publiés par H Company (blog Holo3.1, figure 2), pas nos mesures. La base mesurée par nous dans le même harnais est 50,79 %.
5. **OSWorld-G** : notre n = 470 ne couvre que les éléments avec boîte englobante ; les chiffres officiels H Company (57,5 % pour le 0.8B, 73,1 % pour le 4B) couvrent tout le split. Toujours un astérisque si on compare. Notre 0.8B : 62,55 % (294 / 470), +11,27 pts par rapport à la base (51,28 %).
6. **Attributions corrigées par rapport au premier handoff** : GTA1 = Salesforce AI Research (pas Alibaba) ; KV-Ground = Kingsware et Vocaela AI ; MAI-UI = Alibaba Tongyi Lab ; AdaZoom-GUI = affiliation inconnue.
7. **Écart comblé vers Holo3.1-4B** : de 54,3 % (score officiel 0.8B) à 63,57 %, il reste 2,93 pts, soit 76 % de l'écart comblé.
8. **Part du harnais** : +8,3 pts sur +12,78, soit 65 % du gain (« half the gain » dans le tweet 2 est donc une sous-estimation, pas une exagération).
9. **Autres benchmarks (V3-Super 0.8B, une passe, sans zoom, splits jamais vus)** : ScreenSpot-v2 91,2 %, GroundUI-1K 83,3 %, WebClick 80,8 %. Non optimisés en multi-passe.
10. **Pas encore optimisé** : icônes (41,6 %) contre texte (77,2 %), Creative (54,8 %), Showdown, VMs OSWorld multi-step en direct, gros run RLVR 60K (V5-ULTRA, en attente d'un A100/H100), Ring-Verifier 4K v4 pour passer seul #1 (> 86 %).

---

## 10. Ce qui a été essayé et rejeté (ne pas refaire)

| Essai | Pourquoi rejeté |
|---|---|
| Premières planches matplotlib (« obsidian », puis « white frontier lab ») | 5 couleurs d'accent en concurrence, encadrés d'annotation, pointillés, deux panneaux serrés, étiquettes qui chevauchent la ligne de référence, faux logos géométriques. |
| A. « Launch » (cobalt, gros chiffre en haut à droite) | Rejetée en bloc avec B, C et D : aucune ne convenait. |
| B. « Editorial » (tiges et points, titre serif) | Idem. Le titre serif a été repris dans la version finale. |
| C. « Lab notebook » (tout en monospace, tableau de métadonnées) | Idem. |
| D. « Decomposed gain » (notre barre découpée en 4) | « Pas mal, mais pas fan. » L'idée de décomposition a été reprise dans la Planche 4, en cascade séparée. |
| E. Style Artificial Analysis (une couleur par labo) | Rejetée en bloc avec F, G et H : trop de texte, couleurs et typo pas assez haut de gamme. |
| F. Style Scale Labs (classement horizontal avec IC) | Idem. |
| G. Style Arena en blanc (tuiles + barres + IC) | Idem. |
| H. Tableau type article (« Table 1 ») | Idem. |
| Minimal « encre » (notre barre en noir) | Bien, mais le serif bleu a été préféré. |
| Minimal « vert » (vert anglais + chiffres monospace) | Idem. |

Retour de Paul après toutes ces options : « trop de texte » et « couleurs et typo pas assez haut de gamme ». La solution a été de tout dépouiller et d'utiliser Newsreader + Geist avec un seul bleu.

---

## 11. Checklist avant livraison

- [ ] 5 PNG en 3200 x 1800, fond blanc pur.
- [ ] Aucun violet, aucun noir de fond, aucun emoji, aucun pointillé, aucun encadré.
- [ ] Une seule couleur d'accent (`#1E3FD8`) pour notre modèle.
- [ ] Titre d'une ligne en Newsreader, reste en Geist.
- [ ] Toutes les barres partent de zéro.
- [ ] Nos scores en deux décimales : 63.57, 85.71.
- [ ] Ordre des barres respecté (croissant de gauche à droite sur les Planches 1 et 3).
- [ ] Chaque chiffre vérifié contre les sections 4 à 7.
- [ ] Logos officiels, aucun inventé, GAMA en gris, GTA1 avec Salesforce.
- [ ] Ligne de source présente en bas de chaque planche.
- [ ] Lisible sur un téléphone : ouvrir l'image à 390 px de large, les noms et les valeurs doivent rester lisibles.

---

## 12. Thread X validé (une planche par tweet)

Contrôle automatique : `5/5 PASS` (check-tweet v5, `voice_gate_v5 == 1.0`, `p_human` moyen 0,700), obtenu avant la correction du tweet 3 (« Micro icons » remplacé par « tiny targets ») et non relancé depuis.

**Tweet 1** (256 caractères, joindre la vidéo démo 1080p)
> We just pushed @hcompany_ai Holo-3.1-0.8B from 50.8% to 63.57% (1005/1581) on ScreenSpot-Pro and 51.3% to 62.55% on OSWorld-G, taking #1 worldwide <=1B and beating 72B VLMs. Sharing v1 with a side-by-side 4K demo while pushing closer to Holo3.1-4B (66.5%).

**Tweet 2** (277 caractères, joindre la Planche 1)
> Half the gain needed zero retraining. Wrapping the base 0.8B in an adaptive zoom loop (~2.5 passes), soft-digit decoding, and cyclic top-bar rolling adds +8.3 pts on 4K screens out of the box. As these harnesses commoditize, tiny sub-1B models get weirdly good on weak laptops.

**Tweet 3** (257 caractères, joindre la Planche 2)
> Breaking down the gains: CAD jumps +22.2 pts (38.3% to 60.5%), Scientific +13.8 pts, and tiny targets +14.9 pts, with 234 wins vs only 32 regressions (7.3x ratio). In our misses, GatedDeltaNet dropped 23 pts in the top 12% bar until QK-Restore 75% fixed it.

**Tweet 4** (258 caractères, joindre la Planche 3)
> Also tested cross-family routing (HoloCascade): pairing Holo4-27B native 4K (74.1%, Qwen3.5) with Qwen3-VL models (KV-Ground-8B, Indeed-UI-32B, GUI-Owl-32B) via a strict unseen-app 5-fold arbiter hits 85.71% (1355/1581) on ScreenSpot-Pro, tying GAMA-Cascade.

**Tweet 5** (258 caractères, joindre la Planche 4)
> Upfront on what is NOT optimized yet: Icons (41.6%) still lag Text (77.2%), Showdown, live OSWorld VMs, and a 60K RLVR pass (lining up A100/H100 next). Still early, but @hcompany_ai really nailed how lightweight and hackable Holo-3.1-0.8B and Holo4-27B feel.

**Réponse 6** (lien seul, sous le tweet 5)
> Code, raw benchmark logs, and v2 V5-ULTRA pipeline: https://github.com/Solfanbtc/holo-optimise

**Réponse 7** (237 caractères, sous la réponse 6 : remerciements et tags, hors des tweets principaux pour ne pas manger leurs caractères)
> Built on open weights from the Holo team: thank you @tonywu_71 @BelvezeJules @M_L_Richter @antonio_loison @EmrickSini. And @plcedoz @hparams @AxelMoyal, who led Holo3.1 post-training, and @laurentsifre, who started Holo. cc @GautierCloix

Comptes vérifiés sur X le 7 décembre 2026. Laurent Sifre a quitté H pour Microsoft AI ; Cedoz, Benchekroun et Moyal ont quitté H pour fonder Remanence. Ne pas taguer `@charlesakantor` (ex-CEO) à côté de `@GautierCloix`. Envoyer le lien du thread en message privé à `@emmanuelleff` (communication de H) plutôt que de la taguer.

---

## 13. Vidéo démo : 6 clips 4K réels (Base 0.8B contre notre 0.8B)

Toutes les captures viennent du split officiel ScreenSpot-Pro (`full_sspro_08b_baseline` contre `full_sspro_v2opd27_qk75_zc`). La vidéo actuelle : `site/exports/v1_frontier/demo_base_vs_ours_08b.mp4` (1080p, 25,8 s, 1,33 Mo), script `analysis/render_demo_video.py`. Format validé par Paul : côte à côte épuré. Les deux captures bord à bord (base à gauche, nous à droite), une ligne de légende sous chaque moitié (« Base 0.8B  Miss, 2,769 px off » en rouge `#B5402A`, « Ours 0.8B  Hit, 0.2 px » en bleu `#1E3FD8`), puis l'app et la consigne en gris. Coupes franches entre les 6 clips. Pas d'intro, pas de planche finale, pas de loupe, pas de pastilles ni de fondus : Paul a rejeté la version « slides » (« mode PowerPoint »). Polices Geist et Newsreader dans `design/benchmark-options/fonts/` (OFL).

| # | App | ID | Instruction exacte | Image (relative au dépôt) | Erreur base 0.8B | Erreur notre 0.8B |
|---:|---|---|---|---|---:|---:|
| 1 | Adobe Photoshop | `photoshop_windows_21` | "add new layer" | `data/raw/screenspot_pro/images/photoshop_windows/screenshot_2024-12-05_11-58-50.png` | 2 769,1 px (raté) | 0,2 px (touché) |
| 2 | AutoCAD | `autocad_windows_12` | "lock the foundation layer" | `data/raw/screenspot_pro/images/autocad_windows/screenshot_2024-12-05_09-40-57.png` | 486,9 px (raté) | 0,4 px (touché) |
| 3 | VS Code | `vscode_macos_17` | "Preview the markdown file." | `data/raw/screenspot_pro/images/vscode_mac/screenshot_2024-10-23_19-07-38.png` | 2 166,0 px (raté) | 1,7 px (touché) |
| 4 | DaVinci Resolve | `davinci_macos_43` | "snapping" | `data/raw/screenspot_pro/images/davinci_mac/screenshot_2024-12-01_19-58-00.png` | 1 714,5 px (raté) | 1,7 px (touché) |
| 5 | Blender | `blender_windows_50` | "create a new texture file" | `data/raw/screenspot_pro/images/blender_windows/screenshot_2024-11-28_15-25-36.png` | 1 150,0 px (raté) | 6,5 px (touché) |
| 6 | Android Studio | `android_studio_macos_59` | "search information of project in android studio" | `data/raw/screenspot_pro/images/android_studio_mac/screenshot_2024-11-05_16-04-38.png` | 1 494,3 px (raté) | 3,0 px (touché) |

---

## 14. Sources

- Leaderboard officiel ScreenSpot-Pro : `https://gui-agent.github.io/grounding-leaderboard/`, fichier `results/screenspot_pro.json` au commit `b0f829d` (copie locale : `analysis/leaderboard_screenspot_pro_snapshot.json`).
- H Company, blog Holo3.1, figure 2 (scores officiels Holo3.1-0.8B et 4B).
- GTA1 : `https://huggingface.co/Salesforce/GTA1-32B`, arXiv 2507.05791.
- KV-Ground : `https://huggingface.co/vocaela/KV-Ground-4B-BaseQw3vl`.
- HuzzleWorld : `https://labs.huzzle.com/huzzle-world`.
- GAMA-Cascade : `https://github.com/gamai-io/cua`.
- GroundCascade : arXiv 2611.13177.
- MAI-UI : arXiv 2512.22047.
- AdaZoom-GUI : arXiv 2603.17441.
- Nos rapports bruts (Drive, `Mon Drive/holo-optimise-runs/`) : `pure_08b_cascade_latest/pure_08b_cascade_report.json`, `pure_08b_cascade_predictions.jsonl`, `holo_cascade_world_no1_latest/dual_4k_arbiter_report.json`, `full_sspro_08b_baseline/predictions.jsonl`, `full_sspro_v2opd27_qk75_zc/predictions.jsonl`.

---

## 15. Où sont les fichiers

- Dépôt local : `/Users/paul/Downloads/Holo-optimise`, branche `design/benchmark-options`.
- Planches validées : `design/benchmark-options/min-serif@2x.png`, `serif-plate-2@2x.png`, `serif-plate-3@2x.png`, `serif-plate-4@2x.png`, `serif-plate-5@2x.png`.
- Sources HTML : `design/benchmark-options/plate1-min.html` et `plates-serif.html`.
- Logos : `design/benchmark-options/logos/`.
- Drive : `Mon Drive/Livrables/Twitter/2026-12-07-holo-planche-1-serif/` à `2026-12-07-holo-planche-4-serif/` (chaque dossier contient la planche et le texte de son tweet).

Pour régénérer une planche depuis le HTML (Chrome sans interface, dans `design/benchmark-options/`) :

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 --window-size=1600,900 --virtual-time-budget=8000 --screenshot="$PWD/serif-plate-2@2x.png" "file://$PWD/plates-serif.html?p=2"
```

---

## Annexe A. Code source des planches validées

Les polices viennent de Google Fonts (connexion internet nécessaire). Les logos sont chargés depuis `logos/` à côté du fichier HTML.

### A.1 `design/benchmark-options/plate1-min.html` (Planche 1, ouvrir avec `?v=serif`)

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Plate 1 - minimal</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600&family=Geist+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=block" rel="stylesheet">
<style>
  html, body { margin: 0; background: #fff; }
  .frame { width: 1600px; height: 900px; overflow: hidden; background: #fff; }
  svg { display: block; }
</style>
</head>
<body>
<div class="frame"><svg id="s" width="1600" height="900" viewBox="0 0 1600 900"></svg></div>
<script>
// ScreenSpot-Pro, n = 1,581. Source: docs/HANDOFF_DESIGN_AND_BENCHMARK_CLAUDE.md section 3.2
const DATA = [ // [label, size, accuracy, logo file in logos/, ours]
  ["Claude CU", "n/a", 17.10, "claude-color.svg"], ["GPT-5 min.", "n/a", 18.53, "openai.svg"],
  ["UI-TARS", "72B", 38.14, "bytedance-color.svg"], ["Holo3.1 base", "0.8B", 50.79, "hcompany.svg"],
  ["Qwen2.5-VL", "72B", 53.32, "qwen-color.svg"], ["Holo3.1", "0.8B", 54.30, "hcompany.svg"],
  ["GUI-Owl-1.5", "2B", 57.80, "alibaba-color.svg"], ["Holo2", "8B", 58.89, "hcompany.svg"],
  ["Seed-1.5-VL", "20B", 60.91, "bytedance-color.svg"], ["UI-TARS-1.5", "7B", 61.61, "bytedance-color.svg"],
  ["UI-Venus", "72B", 61.86, "antgroup-color.svg"], ["KV-Ground", "4B", 63.19, "vocaela.webp"],
  ["Holo1.5", "72B", 63.25, "hcompany.svg"], ["HuzzleWorld", "1B", 63.50, "huzzle-favicon.png"],
  ["Ours", "0.8B", 63.57, null, true], ["GTA1", "32B", 63.63, "salesforce-color.svg"],
  ["Holo3.1", "4B", 66.50, "hcompany.svg"],
];

// Three type / colour pairings on one layout.
const THEMES = {
  // Monochrome ink, grotesk only.
  ink:   { sans: "Geist", display: "Geist", dw: 500, dls: -1.6, ink: "#0B0B0C", mute: "#8A8F98", bar: "#ECEDEF", ours: "#0B0B0C" },
  // Book serif headline, deep ultramarine accent.
  serif: { sans: "Geist", display: "Newsreader", dw: 400, dls: -1.0, ink: "#111318", mute: "#8A8F98", bar: "#E9EDF5", ours: "#1E3FD8" },
  // Grotesk + mono numerals, deep racing green accent.
  green: { sans: "Geist", display: "Geist", dw: 400, dls: -1.8, ink: "#0E1411", mute: "#8C948F", bar: "#EAEEEC", ours: "#0F5C3F", mono: true },
};
const T = THEMES[new URLSearchParams(location.search).get("v") || "ink"];

const NS = "http://www.w3.org/2000/svg", svg = document.getElementById("s");
function txt(x, y, s, o = {}) {
  const e = document.createElementNS(NS, "text");
  const a = { x, y, "font-family": o.ff || T.sans, "font-size": o.fs || 14, "font-weight": o.fw || 400,
    fill: o.fill || T.ink, "text-anchor": o.anchor || "start", "letter-spacing": o.ls || 0 };
  for (const k in a) e.setAttribute(k, a[k]);
  e.textContent = s; svg.appendChild(e);
}
function node(tag, a) { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; }
const rect = (a) => node("rect", a);
// Official lab mark, fitted in a 52 x 26 box centred on (x, cy). Ours: a plain accent ring.
function logo(x, cy, file) {
  if (!file) {
    node("circle", { cx: x, cy, r: 12, fill: T.ours });
    node("circle", { cx: x, cy, r: 4.8, fill: "#fff" });
    return;
  }
  node("image", { href: "logos/" + file, x: x - 26, y: cy - 13, width: 52, height: 26, preserveAspectRatio: "xMidYMid meet" });
}

function render() {
  const NUM = T.mono ? "Geist Mono" : T.sans;
  txt(96, 104, "ScreenSpot-Pro", { fs: 17, fw: 500, fill: T.mute });
  txt(96, 168, "0.8B, ahead of every 72B model.", { ff: T.display, fs: 58, fw: T.dw, ls: T.dls });

  const base = 726, top = 262, max = 70, h = (a) => (a / max) * (base - top);
  const x0 = 96, x1 = 1504, slot = (x1 - x0) / DATA.length, bw = 30;
  DATA.forEach(([name, size, acc, file, ours], i) => {
    const x = x0 + slot * (i + 0.5), bh = h(acc);
    rect({ x: x - bw / 2, y: base - bh, width: bw, height: bh, fill: ours ? T.ours : T.bar });
    txt(x, base - bh - 12, ours ? acc.toFixed(2) : acc.toFixed(1),
      { ff: NUM, fs: ours ? 17 : 12.5, fw: ours ? 600 : 400, fill: ours ? T.ours : T.mute, anchor: "middle" });
    logo(x, base + 28, file);
    txt(x, base + 64, name, { fs: 12.5, fw: ours ? 600 : 400, fill: ours ? T.ours : T.ink, anchor: "middle" });
    txt(x, base + 83, size, { ff: NUM, fs: 12, fill: ours ? T.ours : T.mute, anchor: "middle" });
  });
  txt(96, 852, "Source: GUI-Agent/grounding-leaderboard, H Company. n = 1,581. Logos are trademarks of their owners.", { fs: 11.5, fill: "#B3B7BE" });
}
Promise.all(["400 20px Geist", "500 20px Geist", "600 20px Geist", "400 20px 'Geist Mono'", "600 20px 'Geist Mono'", "400 20px Newsreader"]
  .map((f) => document.fonts.load(f))).then(render);
</script>
</body>
</html>
```

### A.2 `design/benchmark-options/plates-serif.html` (Planches 2 à 5, ouvrir avec `?p=2` à `?p=5`)

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Plates 2-4 - serif blue</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=block" rel="stylesheet">
<style>
  html, body { margin: 0; background: #fff; }
  .frame { width: 1600px; height: 900px; overflow: hidden; background: #fff; }
  svg { display: block; }
</style>
</head>
<body>
<div class="frame"><svg id="s" width="1600" height="900" viewBox="0 0 1600 900"></svg></div>
<script>
// Same system as plate1-min.html?v=serif. All figures: docs/HANDOFF_DESIGN_AND_BENCHMARK_CLAUDE.md
const INK = "#111318", MUTE = "#8A8F98", FAINT = "#B3B7BE", BAR = "#E9EDF5", OURS = "#1E3FD8";
const SANS = "Geist", SERIF = "Newsreader";
const GRAYSCALE = new Set(["gamai.png"]);

const NS = "http://www.w3.org/2000/svg", svg = document.getElementById("s");
function node(tag, a) { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; }
function txt(x, y, s, o = {}) {
  const e = node("text", { x, y, "font-family": o.ff || SANS, "font-size": o.fs || 14, "font-weight": o.fw || 400,
    fill: o.fill || INK, "text-anchor": o.anchor || "start", "letter-spacing": o.ls || 0 });
  e.textContent = s;
}
const rect = (a) => node("rect", a);
function logo(x, cy, file) {
  if (file === "ours") {
    node("circle", { cx: x, cy, r: 12, fill: OURS });
    node("circle", { cx: x, cy, r: 4.8, fill: "#fff" });
  } else if (file && file.startsWith("#")) { // no public logo: neutral initials
    node("circle", { cx: x, cy, r: 12, fill: "#fff", stroke: "#D5D9E0" });
    txt(x, cy + 4, file.slice(1), { fs: 10, fw: 600, fill: MUTE, anchor: "middle" });
  } else if (file) {
    const img = node("image", { href: "logos/" + file, x: x - 26, y: cy - 13, width: 52, height: 26, preserveAspectRatio: "xMidYMid meet" });
    if (GRAYSCALE.has(file)) img.setAttribute("style", "filter: grayscale(1)"); // official mark is purple, banned in this DA
  }
}
function header(eyebrow, title) {
  txt(96, 104, eyebrow, { fs: 17, fw: 500, fill: MUTE });
  txt(96, 168, title, { ff: SERIF, fs: 58, ls: -1.0 });
}
function footer(s) { txt(96, 852, s, { fs: 11.5, fill: FAINT }); }
function swatch(x, y, fill, label) {
  rect({ x, y: y - 11, width: 12, height: 12, fill });
  txt(x + 20, y, label, { fs: 14, fill: INK });
}

// =====================================================================
// Plate 2. Same 0.8B, before and after, per official ScreenSpot-Pro segment.
// =====================================================================
function plate2() {
  header("ScreenSpot-Pro, same 0.8B before and after", "Biggest gains on the hardest screens.");
  swatch(1290, 104, BAR, "Base 0.8B");
  swatch(1412, 104, OURS, "Ours 0.8B");
  // [segment, n, base %, ours %]
  const SEG = [
    ["Overall", 1581, 50.79, 63.57],
    ["CAD", 261, 38.31, 60.54], ["Tiny targets", 929, 37.03, 51.88], ["Icons", 604, 27.32, 41.56],
    ["Scientific", 254, 52.36, 66.14], ["Development", 299, 48.83, 61.87], ["Text", 977, 65.30, 77.18],
    ["Office", 230, 69.57, 79.57], ["Creative", 341, 45.45, 54.84], ["OS", 196, 55.61, 63.27],
  ];
  const base = 726, top = 262, max = 85, h = (a) => (a / max) * (base - top);
  const x0 = 96, x1 = 1504, slot = (x1 - x0) / SEG.length, bw = 30, gap = 6;
  SEG.forEach(([name, n, b, o], i) => {
    const cx = x0 + slot * (i + 0.5), xb = cx - gap / 2 - bw, xo = cx + gap / 2;
    rect({ x: xb, y: base - h(b), width: bw, height: h(b), fill: BAR });
    rect({ x: xo, y: base - h(o), width: bw, height: h(o), fill: OURS });
    txt(xb + bw / 2, base - h(b) - 10, b.toFixed(i === 0 ? 2 : 1), { fs: 12, fill: MUTE, anchor: "middle" });
    txt(xo + bw / 2, base - h(o) - 10, o.toFixed(i === 0 ? 2 : 1), { fs: 12.5, fw: 600, fill: OURS, anchor: "middle" });
    txt(cx, base + 34, name, { fs: 13, fw: i === 0 ? 600 : 400, anchor: "middle" });
    txt(cx, base + 58, "+" + (o - b).toFixed(1), { fs: 17, fw: 600, fill: OURS, anchor: "middle" });
    txt(cx, base + 80, "n = " + n.toLocaleString("en-US"), { fs: 11.5, fill: MUTE, anchor: "middle" });
  });
  node("line", { x1: x0 + slot, x2: x0 + slot, y1: top + 20, y2: base + 84, stroke: "#E4E7EC" });
  footer("Paired on the same 1,581 screens: 234 fixed, 32 broken (McNemar p = 4.2e-39). Tiny targets: < 0.05% of screen area. Strict 5-fold unseen-app OOF.");
}

// =====================================================================
// Plate 3. HoloCascade in the ScreenSpot-Pro top 10.
// =====================================================================
function plate3() {
  header("ScreenSpot-Pro, top 10 worldwide", "HoloCascade ties #1, on unseen apps.");
  // [label, sub, score, logo, note above bar]
  const TOP = [
    ["AdaZoom-GUI-4B", "+ Qwen3.5-397B", 76.79, "#AZ"],
    ["MAI-UI-32B", "Tongyi Lab", 77.46, "alibaba-color.svg"],
    ["Holo2-235B", "agentic", 78.49, "hcompany.svg"],
    ["KV-Ground-8B", "GUI-Owl zoom", 80.52, "vocaela.webp"],
    ["KV-Ground-8B", "+ Qwen3.5 router", 80.90, "vocaela.webp"],
    ["Indeed-UI-8B", "zoom-in", 80.96, "indeed-color.svg"],
    ["Indeed-UI-32B", "best single model", 82.73, "indeed-color.svg"],
    ["GroundCascade", "Indeed-32B + KV-8B", 85.14, "indeed-color.svg"],
    ["GAMA-Cascade", "tuned on test set", 85.71, "gamai.png"],
    ["HoloCascade", "unseen-app OOF", 85.71, "ours", true],
  ];
  const base = 726, top = 262, max = 90, h = (a) => (a / max) * (base - top);
  const x0 = 96, x1 = 1504, slot = (x1 - x0) / TOP.length, bw = 44;
  TOP.forEach(([name, sub, acc, file, ours], i) => {
    const x = x0 + slot * (i + 0.5), bh = h(acc);
    rect({ x: x - bw / 2, y: base - bh, width: bw, height: bh, fill: ours ? OURS : BAR });
    txt(x, base - bh - 12, acc.toFixed(2), { fs: ours ? 17 : 13, fw: ours ? 600 : 400, fill: ours ? OURS : MUTE, anchor: "middle" });
    logo(x, base + 28, file);
    txt(x, base + 64, name, { fs: 13, fw: ours ? 600 : 400, fill: ours ? OURS : INK, anchor: "middle" });
    txt(x, base + 83, sub, { fs: 12, fill: ours ? OURS : MUTE, anchor: "middle" });
  });
  footer("HoloCascade: Holo4-27B (Qwen3.5) + Qwen3-VL specialists, arbiter trained 5-fold on unseen apps, 1,355 / 1,581. GAMA-Cascade thresholds tuned on ScreenSpot-Pro, per its authors.");
}

// =====================================================================
// Plate 4. Four steps from 50.8 to 63.57, and what failed.
// =====================================================================
function plate4() {
  header("ScreenSpot-Pro, how the 0.8B got there", "Four steps, one 0.8B model.");
  // [label, sub, from, to, kind]
  const STEPS = [
    ["Base", "Holo3.1-0.8B, 1 pass", 0, 50.79, "base"],
    ["Harness", "zero retraining", 50.79, 59.10, "step"],
    ["Post-training", "OPD + QK-Restore", 59.10, 62.50, "step"],
    ["Self-cascade", "8 views, 0.8B only", 62.50, 63.57, "step"],
    ["Ours", "pure 0.8B", 0, 63.57, "ours"],
    ["Holo3.1-4B", "H Company, 5x larger", 0, 66.50, "target"],
  ];
  const base = 726, top = 262, max = 70, h = (a) => (a / max) * (base - top);
  const x0 = 96, x1 = 1060, slot = (x1 - x0) / STEPS.length, bw = 52;
  STEPS.forEach(([name, sub, from, to, kind], i) => {
    const x = x0 + slot * (i + 0.5);
    const y = base - h(to), hh = h(to) - h(from);
    if (kind === "target") rect({ x: x - bw / 2 + 0.75, y: y + 0.75, width: bw - 1.5, height: hh - 1.5, fill: "#fff", stroke: "#C9CFDA", "stroke-width": 1.5 });
    else rect({ x: x - bw / 2, y, width: bw, height: hh, fill: kind === "base" ? BAR : OURS, opacity: kind === "step" ? 0.55 : 1 });
    // connector from the top of this bar to the next bar
    if (i < 3) node("line", { x1: x + bw / 2, x2: x + slot - bw / 2, y1: y + 0.5, y2: y + 0.5, stroke: "#C9CFDA" });
    const label = kind === "step" ? "+" + (to - from).toFixed(1) : to.toFixed(2);
    txt(x, y - 12, label, { fs: kind === "ours" ? 17 : 13.5, fw: kind === "base" || kind === "target" ? 400 : 600,
      fill: kind === "base" || kind === "target" ? MUTE : OURS, anchor: "middle" });
    if (kind === "target") logo(x, base + 28, "hcompany.svg");
    if (kind === "ours") logo(x, base + 28, "ours");
    txt(x, base + 64, name, { fs: 13, fw: kind === "ours" ? 600 : 400, fill: kind === "ours" ? OURS : INK, anchor: "middle" });
    txt(x, base + 83, sub, { fs: 12, fill: MUTE, anchor: "middle" });
  });

  // What failed: negative deltas, drawn down from a zero line on the same pixel scale.
  const fx = 1180;
  txt(fx, 300, "What failed", { ff: SERIF, fs: 30 });
  const FAIL = [
    ["Full SFT", "no QK-Restore", "OSWorld-G", -14.9],
    ["Toolbar carving", "in pass 1", "200-screen subset", -7.5],
    ["Frozen", "dual head", "OSWorld-G", -1.5],
  ];
  const z = 350, colW = 108, fbw = 44, ly = 520;
  node("line", { x1: fx, x2: 1504, y1: z + 0.5, y2: z + 0.5, stroke: "#C9CFDA" });
  FAIL.forEach(([l1, l2, bench, d], i) => {
    const x = fx + colW * (i + 0.5), hh = h(-d);
    rect({ x: x - fbw / 2, y: z + 1, width: fbw, height: hh, fill: "#F3D9D3" });
    txt(x, z + hh + 22, d.toFixed(1), { fs: 14, fw: 600, fill: "#B5402A", anchor: "middle" });
    txt(x, ly, l1, { fs: 12.5, anchor: "middle" });
    txt(x, ly + 18, l2, { fs: 12.5, anchor: "middle" });
    txt(x, ly + 38, bench, { fs: 11, fill: MUTE, anchor: "middle" });
  });
  footer("Steps measured on ScreenSpot-Pro (n = 1,581), strict 5-fold unseen-app OOF. Holo3.1-4B as reported by H Company. Ablation deltas in points, on the benchmark named.");
}


// =====================================================================
// Plate 5. Accuracy vs compute (model passes per click), base vs ours, ScreenSpot-Pro full.
// Source: Drive holo-optimise-runs/full_sspro_*/report.json (accuracy, efficiency.mean_passes).
// 63.57 setup: pure_08b_cascade_latest runs its 8 views on every screen, so passes = sum of
// the 8 views' mean_passes = 1 + 2.39 + 3.05 + 3.05 + 2.65 + 2.74 + 2.35 + 1 = 18.2.
// =====================================================================
function plate5() {
  header("ScreenSpot-Pro, accuracy vs model passes per click", "At equal compute, ahead of the base.");
  swatch(1290, 104, "#B3B7BE", "Base 0.8B");
  swatch(1412, 104, OURS, "Ours 0.8B");
  // [passes, accuracy, run]
  const BASE = [[1, 50.79], [2.39, 59.46], [3.05, 59.14]];
  const OURS_PTS = [[1, 52.44], [2.65, 61.54], [3.05, 61.80], [5.03, 62.49], [18.2, 63.57]];
  const X0 = 150, X1 = 1400, Y0 = 726, Y1 = 262, xlo = 0.85, xhi = 26, ylo = 45, yhi = 70;
  const X = (v) => X0 + (Math.log(v) - Math.log(xlo)) / (Math.log(xhi) - Math.log(xlo)) * (X1 - X0);
  const Y = (v) => Y0 - (v - ylo) / (yhi - ylo) * (Y0 - Y1);
  // grid and axis labels
  [45, 50, 55, 60, 65, 70].forEach((v) => {
    node("line", { x1: X0, x2: 1504, y1: Y(v) + 0.5, y2: Y(v) + 0.5, stroke: v === ylo ? "#C9CFDA" : "#EEF0F4" });
    txt(X0 - 16, Y(v) + 4, v + "%", { fs: 12, fill: MUTE, anchor: "end" });
  });
  [1, 2, 4, 8, 16].forEach((v) => txt(X(v), Y0 + 28, v === 1 ? "1 pass" : v + " passes", { fs: 12, fill: MUTE, anchor: "middle" }));
  txt(X0, Y0 + 62, "Model passes per click (log scale). More passes = more compute and more time.", { fs: 12, fill: MUTE });
  // Holo3.1-4B reference
  node("line", { x1: X0, x2: 1504, y1: Y(66.5) + 0.5, y2: Y(66.5) + 0.5, stroke: "#C9CFDA", "stroke-width": 1.5 });
  txt(1504, Y(66.5) - 10, "Holo3.1-4B, 5x larger, 1 pass: 66.50", { fs: 12.5, fill: MUTE, anchor: "end" });
  // curves
  const path = (pts) => pts.map(([x, y], i) => (i ? "L" : "M") + X(x).toFixed(1) + " " + Y(y).toFixed(1)).join(" ");
  node("path", { d: path(BASE), fill: "none", stroke: "#B3B7BE", "stroke-width": 2 });
  node("path", { d: path(OURS_PTS), fill: "none", stroke: OURS, "stroke-width": 2.5 });
  BASE.forEach(([x, y]) => node("circle", { cx: X(x), cy: Y(y), r: 5, fill: "#fff", stroke: "#B3B7BE", "stroke-width": 2 }));
  OURS_PTS.forEach(([x, y]) => node("circle", { cx: X(x), cy: Y(y), r: 5.5, fill: OURS }));
  // equal-compute bracket at 3.05 passes
  const bx = X(3.05) + 22;
  node("line", { x1: bx, x2: bx, y1: Y(61.80), y2: Y(59.14), stroke: OURS, "stroke-width": 1.5 });
  node("line", { x1: bx - 6, x2: bx, y1: Y(61.80), y2: Y(61.80), stroke: OURS, "stroke-width": 1.5 });
  node("line", { x1: bx - 6, x2: bx, y1: Y(59.14), y2: Y(59.14), stroke: OURS, "stroke-width": 1.5 });
  txt(bx + 12, Y(60.47) - 4, "+2.7 pts", { fs: 17, fw: 600, fill: OURS });
  txt(bx + 12, Y(60.47) + 16, "same zoom harness, same 3 passes, same time", { fs: 12, fill: MUTE });
  // point labels
  txt(X(1) + 12, Y(50.79) + 20, "Base, 1 pass: 50.79", { fs: 12.5, fill: MUTE });
  txt(X(1) - 2, Y(52.44) - 14, "52.44", { fs: 12.5, fw: 600, fill: OURS, anchor: "middle" });
  txt(X(2.39) - 8, Y(59.46) + 30, "Base + zoom, no retraining: 59.46", { fs: 12.5, fill: MUTE });
  txt(X(5.03), Y(62.49) - 14, "62.49", { fs: 12.5, fw: 600, fill: OURS, anchor: "middle" });
  txt(X(18.2), Y(63.57) - 30, "63.57", { fs: 17, fw: 600, fill: OURS, anchor: "middle" });
  txt(X(18.2), Y(63.57) - 12, "8-view self-cascade, 18 passes", { fs: 12, fill: OURS, anchor: "middle" });
  footer("n = 1,581. Best run per budget for each model; passes are batch-independent. At 3 passes, base 2,990 ms vs ours 2,969 ms per click (same batch of 4). Holo3.1-4B as reported by H Company.");
}

const p = new URLSearchParams(location.search).get("p") || "2";
Promise.all(["400 20px Geist", "500 20px Geist", "600 20px Geist", "400 20px Newsreader"].map((f) => document.fonts.load(f)))
  .then(() => ({ 2: plate2, 3: plate3, 4: plate4, 5: plate5 })[p]());
</script>
</body>
</html>
```

### A.3 Logos SVG en ligne (pour reconstruire sans le dépôt)

Les logos PNG/WebP (`huzzle-favicon.png`, `vocaela.webp`, `gamai.png`) ne peuvent pas être copiés ici : les récupérer depuis le dépôt ou les sources de la section 8.

`claude-color.svg`

```svg
<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Claude</title><path d="M4.709 15.955l4.72-2.647.08-.23-.08-.128H9.2l-.79-.048-2.698-.073-2.339-.097-2.266-.122-.571-.121L0 11.784l.055-.352.48-.321.686.06 1.52.103 2.278.158 1.652.097 2.449.255h.389l.055-.157-.134-.098-.103-.097-2.358-1.596-2.552-1.688-1.336-.972-.724-.491-.364-.462-.158-1.008.656-.722.881.06.225.061.893.686 1.908 1.476 2.491 1.833.365.304.145-.103.019-.073-.164-.274-1.355-2.446-1.446-2.49-.644-1.032-.17-.619a2.97 2.97 0 01-.104-.729L6.283.134 6.696 0l.996.134.42.364.62 1.414 1.002 2.229 1.555 3.03.456.898.243.832.091.255h.158V9.01l.128-1.706.237-2.095.23-2.695.08-.76.376-.91.747-.492.584.28.48.685-.067.444-.286 1.851-.559 2.903-.364 1.942h.212l.243-.242.985-1.306 1.652-2.064.73-.82.85-.904.547-.431h1.033l.76 1.129-.34 1.166-1.064 1.347-.881 1.142-1.264 1.7-.79 1.36.073.11.188-.02 2.856-.606 1.543-.28 1.841-.315.833.388.091.395-.328.807-1.969.486-2.309.462-3.439.813-.042.03.049.061 1.549.146.662.036h1.622l3.02.225.79.522.474.638-.079.485-1.215.62-1.64-.389-3.829-.91-1.312-.329h-.182v.11l1.093 1.068 2.006 1.81 2.509 2.33.127.578-.322.455-.34-.049-2.205-1.657-.851-.747-1.926-1.62h-.128v.17l.444.649 2.345 3.521.122 1.08-.17.353-.608.213-.668-.122-1.374-1.925-1.415-2.167-1.143-1.943-.14.08-.674 7.254-.316.37-.729.28-.607-.461-.322-.747.322-1.476.389-1.924.315-1.53.286-1.9.17-.632-.012-.042-.14.018-1.434 1.967-2.18 2.945-1.726 1.845-.414.164-.717-.37.067-.662.401-.589 2.388-3.036 1.44-1.882.93-1.086-.006-.158h-.055L4.132 18.56l-1.13.146-.487-.456.061-.746.231-.243 1.908-1.312-.006.006z" fill="#D97757" fill-rule="nonzero"></path></svg>
```

`openai.svg`

```svg
<svg fill="currentColor" fill-rule="evenodd" height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>OpenAI</title><path d="M9.205 8.658v-2.26c0-.19.072-.333.238-.428l4.543-2.616c.619-.357 1.356-.523 2.117-.523 2.854 0 4.662 2.212 4.662 4.566 0 .167 0 .357-.024.547l-4.71-2.759a.797.797 0 00-.856 0l-5.97 3.473zm10.609 8.8V12.06c0-.333-.143-.57-.429-.737l-5.97-3.473 1.95-1.118a.433.433 0 01.476 0l4.543 2.617c1.309.76 2.189 2.378 2.189 3.948 0 1.808-1.07 3.473-2.76 4.163zM7.802 12.703l-1.95-1.142c-.167-.095-.239-.238-.239-.428V5.899c0-2.545 1.95-4.472 4.591-4.472 1 0 1.927.333 2.712.928L8.23 5.067c-.285.166-.428.404-.428.737v6.898zM12 15.128l-2.795-1.57v-3.33L12 8.658l2.795 1.57v3.33L12 15.128zm1.796 7.23c-1 0-1.927-.332-2.712-.927l4.686-2.712c.285-.166.428-.404.428-.737v-6.898l1.974 1.142c.167.095.238.238.238.428v5.233c0 2.545-1.974 4.472-4.614 4.472zm-5.637-5.303l-4.544-2.617c-1.308-.761-2.188-2.378-2.188-3.948A4.482 4.482 0 014.21 6.327v5.423c0 .333.143.571.428.738l5.947 3.449-1.95 1.118a.432.432 0 01-.476 0zm-.262 3.9c-2.688 0-4.662-2.021-4.662-4.519 0-.19.024-.38.047-.57l4.686 2.71c.286.167.571.167.856 0l5.97-3.448v2.26c0 .19-.07.333-.237.428l-4.543 2.616c-.619.357-1.356.523-2.117.523zm5.899 2.83a5.947 5.947 0 005.827-4.756C22.287 18.339 24 15.84 24 13.296c0-1.665-.713-3.282-1.998-4.448.119-.5.19-.999.19-1.498 0-3.401-2.759-5.947-5.946-5.947-.642 0-1.26.095-1.88.31A5.962 5.962 0 0010.205 0a5.947 5.947 0 00-5.827 4.757C1.713 5.447 0 7.945 0 10.49c0 1.666.713 3.283 1.998 4.448-.119.5-.19 1-.19 1.499 0 3.401 2.759 5.946 5.946 5.946.642 0 1.26-.095 1.88-.309a5.96 5.96 0 004.162 1.713z"></path></svg>
```

`bytedance-color.svg`

```svg
<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>ByteDance</title><path d="M14.944 18.587l-1.704-.445V10.01l1.824-.462c1-.254 1.84-.461 1.88-.453.032 0 .056 2.235.056 4.972v4.973l-.176-.008c-.104 0-.952-.207-1.88-.446z" fill="#00C8D2" fill-rule="nonzero"></path><path d="M7 16.542c0-2.736.024-4.98.064-4.98.032-.008.872.2 1.88.454l1.816.461-.016 4.05-.024 4.049-1.632.422c-.896.23-1.736.445-1.856.469L7 21.523v-4.98z" fill="#3C8CFF" fill-rule="nonzero"></path><path d="M19.24 12.477c0-9.03.008-9.515.144-9.475.072.024.784.207 1.576.406.792.207 1.576.405 1.744.445l.296.08-.016 8.56-.024 8.568-1.624.414c-.888.23-1.728.437-1.856.47l-.24.055v-9.523z" fill="#78E6DC" fill-rule="nonzero"></path><path d="M1 12.509c0-4.678.024-8.505.064-8.505.032 0 .872.207 1.872.454l1.824.461v7.582c0 4.16-.016 7.574-.032 7.574-.024 0-.872.215-1.88.47L1 21.013v-8.505z" fill="#325AB4"></path></svg>
```

`qwen-color.svg`

```svg
<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Qwen</title><path d="M19.713 2.825h-5.907c0-.251-.066-.503-.196-.728L12.819.728A1.46 1.46 0 0 0 11.559 0h-1.58c-.52 0-1 .275-1.26.728l-2.42 4.19a1.45 1.45 0 0 0 0 1.453l.791 1.37c.26.448.74.727 1.26.727h11.36c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451l-.79-1.37a1.46 1.46 0 0 0-1.26-.728zM.195 9.905l2.951 5.115a1.46 1.46 0 0 0-.531.531l-.791 1.37a1.45 1.45 0 0 0 0 1.452l.79 1.37c.26.448.74.727 1.26.727h4.84c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451L5.086 7.083a1.46 1.46 0 0 0-1.26-.728h-1.58c-.52 0-1 .276-1.26.728l-.79 1.37a1.45 1.45 0 0 0 0 1.452m15.888 13.367 2.951-5.115c.217.125.469.196.728.196h1.582c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451l-2.42-4.191a1.46 1.46 0 0 0-1.259-.728h-1.582c-.52 0-1 .276-1.259.728l-5.678 9.838a1.45 1.45 0 0 0 0 1.452l.79 1.37c.26.448.74.727 1.26.727h1.582c.52 0 1-.275 1.26-.728z" fill="#082dff"></path></svg>
```

`alibaba-color.svg`

```svg
<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Alibaba</title><path d="M24 14.014c-2.8 1.512-5.62 2.896-8.759 3.524-.7.139-1.476.139-2.187.043-.678-.085-1.017-.682-.776-1.31.23-.585.536-1.181.93-1.671.852-1.065 1.814-2.034 2.678-3.088a15.75 15.75 0 001.422-2.054c.306-.511.164-1.129-.372-1.384-.897-.437-1.859-.745-2.81-1.075-.11-.043-.274.074-.492.149.273.244.47.425.743.67-2.821.48-5.49 1.16-8.08 2.098-.012.053-.033.095-.023.117.383.585.208 1.032-.35 1.394a2.365 2.365 0 00-.568.522c1.706.5 3.226.213 4.68-.735-.087-.127-.175-.244-.262-.372.546.096.874.394.918.862.011.107-.054.213-.087.32-.077-.086-.175-.17-.24-.267-.045-.064-.056-.138-.088-.245-1.728 1.15-3.587 1.438-5.632.842 0 .404-.022.745.011 1.075.022.287-.098.415-.36.564-.591.362-1.204.735-1.696 1.214-.59.585-.371 1.299.427 1.597.907.34 1.859.35 2.81.234 1.126-.139 2.23-.32 3.456-.49-1.433.67-2.844 1.14-4.33 1.33-1.04.14-2.078.214-3.106-.084-1.476-.415-2.133-1.501-1.75-2.96.361-1.363 1.236-2.449 2.176-3.45 3.139-3.332 7.108-5.024 11.7-5.365 1.072-.074 2.155.064 3.16.511 1.411.639 2.002 1.99 1.313 3.354-.448.905-1.072 1.735-1.695 2.555-.612.809-1.301 1.554-1.946 2.331-.186.234-.361.48-.503.745-.274.5-.088.83.492.778 1.213-.118 2.45-.213 3.62-.511 1.716-.437 3.389-1.054 5.084-1.597.175-.043.339-.107.492-.17z" fill="#FF6003" fill-rule="evenodd"></path></svg>
```

`antgroup-color.svg`

```svg
<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>AntGroup</title><path d="M9.797 6.282a.451.451 0 01-.336-.315 1.019 1.019 0 010-.505c.156-.86.3-1.725.501-2.577.14-.7.42-1.367.823-1.96.305-.431.75-.746 1.262-.89.877-.217 1.24.629.937 1.348-.259.593-.877.914-1.334 1.348-.835.795-1.096 2.14-1.336 3.212a.427.427 0 01-.186.277.437.437 0 01-.331.062z" fill="url(#lobe-icons-ant-group-0-_R_0_)" transform="translate(3)"></path><path d="M6.334 4.672c.33-.121.682.146.946.297.278.145.587.219.901.214.231.01.466 0 .688.018 4.098.176 7.484 3.22 8.05 7.237.565 4.016-1.852 7.859-5.745 9.134-3.894 1.276-8.153-.38-10.126-3.935A8.339 8.339 0 013.133 7.081c.348-.278.716-.53 1.102-.755a8.404 8.404 0 001.318-.79c.28-.243.45-.742.781-.864zm4.406 2.15c-2.841.003-4.898 2.533-4.628 5.642.27 3.109 2.781 5.641 5.613 5.665 2.832.024 4.932-2.512 4.658-5.644-.273-3.133-2.802-5.666-5.643-5.663zm.357.57a4.707 4.707 0 013.304 1.446 5.703 5.703 0 011.643 3.49 4.841 4.841 0 01-1.141 3.705v.015a3.923 3.923 0 01-2.808 1.303 4.664 4.664 0 01-3.367-1.387 5.678 5.678 0 01-1.71-3.518 4.832 4.832 0 011.14-3.753 3.923 3.923 0 012.813-1.3h.126z" fill="url(#lobe-icons-ant-group-1-_R_0_)" transform="translate(3)"></path><path d="M2.346 2.054a1.26 1.26 0 01.384-.594.842.842 0 011.165.11c.694.82.169 2.078.142 3.02.013.805.208 1.597.57 2.318.084.134.147.279.186.43a.539.539 0 01-.3.577c-.345.17-.568-.19-.709-.446-.324-.6-.617-1.216-.877-1.846a8.698 8.698 0 01-.618-1.987 7.523 7.523 0 01-.051-.37 3.717 3.717 0 01-.024-.34 2.506 2.506 0 01.132-.872z" fill="url(#lobe-icons-ant-group-2-_R_0_)" transform="translate(3)"></path><defs><linearGradient id="lobe-icons-ant-group-0-_R_0_" x1="31.373%" x2="61.365%" y1="95.551%" y2="-.348%"><stop offset="0%" stop-color="#06F"></stop><stop offset="20%" stop-color="#1677FF"></stop><stop offset="100%" stop-color="#04A6FF"></stop></linearGradient><linearGradient id="lobe-icons-ant-group-1-_R_0_" x1="4.366%" x2="94.359%" y1="65.982%" y2="32.918%"><stop offset="0%" stop-color="#06F"></stop><stop offset="20%" stop-color="#1677FF"></stop><stop offset="100%" stop-color="#04A6FF"></stop></linearGradient><linearGradient id="lobe-icons-ant-group-2-_R_0_" x1="56.255%" x2="45.986%" y1="99.257%" y2="1.384%"><stop offset="0%" stop-color="#06F"></stop><stop offset="20%" stop-color="#1677FF"></stop><stop offset="100%" stop-color="#04A6FF"></stop></linearGradient></defs></svg>
```

`salesforce-color.svg`

```svg
<svg role="img" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><title>Salesforce</title><path fill="#00A1E0" d="M10.006 5.415a4.195 4.195 0 013.045-1.306c1.56 0 2.954.9 3.69 2.205.63-.3 1.35-.45 2.1-.45 2.85 0 5.159 2.34 5.159 5.22s-2.31 5.22-5.176 5.22c-.345 0-.69-.044-1.02-.104a3.75 3.75 0 01-3.3 1.95c-.6 0-1.155-.15-1.65-.375A4.314 4.314 0 018.88 20.4a4.302 4.302 0 01-4.05-2.82c-.27.062-.54.076-.825.076-2.204 0-4.005-1.8-4.005-4.05 0-1.5.811-2.805 2.01-3.51-.255-.57-.39-1.2-.39-1.846 0-2.58 2.1-4.65 4.65-4.65 1.53 0 2.85.705 3.72 1.8"/></svg>
```

`indeed-color.svg`

```svg
<svg role="img" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><title>Indeed</title><path fill="#2164F3" d="M11.566 21.5633v-8.762c.2553.0231.5009.0346.758.0346 1.2225 0 2.3739-.3206 3.3506-.8928v9.6182c0 .8219-.1957 1.4287-.5757 1.8338-.378.4033-.8808.6049-1.491.6049-.6007 0-1.0766-.2016-1.468-.6183-.3781-.4032-.5739-1.01-.5739-1.8184zM11.589.5659c2.5447-.8929 5.4424-.8449 7.6186.987.405.3687.8673.8334 1.0515 1.3806.2207.6913-.7695-.073-.9057-.167-.71-.4532-1.4182-.8334-2.2127-1.0946C12.8614.3873 8.8122 2.709 6.2945 6.315c-1.0516 1.5939-1.7367 3.2721-2.299 5.1174-.0614.2017-.1094.4647-.2207.6413-.1113.2036-.048-.5453-.048-.5702.0845-.7623.2438-1.4997.4414-2.237C5.3292 5.3375 7.897 2.0655 11.5891.5658zm4.9281 7.0587c0 1.6686-1.353 3.0224-3.0205 3.0224-1.6677 0-3.0186-1.3538-3.0186-3.0224 0-1.6687 1.351-3.0224 3.0186-3.0224 1.6676 0 3.0205 1.3518 3.0205 3.0224Z"/></svg>
```

`hcompany.svg`

```svg
<svg width="1035" height="600" viewBox="0 0 1035 600" xmlns="http://www.w3.org/2000/svg"><circle cx="300" cy="300" r="300" fill="#1F2937"/><rect x="838" y="195" width="54" height="220" fill="#1F2937"/><rect x="1035" y="282" width="45" height="197" transform="rotate(90 1035 282)" fill="#1F2937"/><rect x="981" y="195" width="54" height="220" fill="#1F2937"/></svg>
```

# IndustryGuard Gen

Inpainting conditionnel par diffusion (DDPM) pour générer des défauts localisés sur des textures industrielles saines, puis mesure de leur utilité pour entraîner un segmenteur léger de défauts **réels** (MVTec AD).

Projet du cours « IA générative visuelle » (fiche 03), EMSI Marrakech. Catégories : **leather** (cuir) et **tile** (tuile).

## Équipe et contributions

| Membre | Contribution |
|---|---|
| Oussama Aanfar | générateur par diffusion (U-Net, entraînement, ablation A/B/C), rédaction de l'article |
| Zakaria Blibil | préparation des données, défauts procéduraux, contrôle des fuites |
| Makhloufi Nouamane | segmenteurs et métriques |
| Adam Rafia | analyse des échecs, figures, réglage du seuil |

## Principe

- **Entrée** : une texture saine `x` et un masque binaire `m`.
- **Sortie** : la texture avec un défaut localisé **dans** `m`, le reste inchangé.
- **Évaluation applicative** : un petit segmenteur binaire est entraîné avec différentes sources de défauts, puis testé sur les **vrais** défauts de MVTec AD (jamais vus à l'entraînement).

## Données

| Source | Usage |
|---|---|
| MVTec AD `train/good` | entraînement et validation (leather 221 + 24, tile 207 + 23) |
| MVTec AD `test` + `ground_truth` | **test uniquement** (leather 124 images, tile 117) |

Les partitions sont figées dans `configs/splits_v1.json` (noms de fichiers seulement). Les images sont redimensionnées à 256×256 (tailles d'origine : 1024×1024 pour le cuir, 840×840 pour la tuile), puis découpées en patchs 64×64.

Les vrais défauts ne servent jamais à l'entraînement : le générateur et les segmenteurs apprennent avec des défauts **procéduraux** (et, pour S-C, S-C2 et S-D, des défauts générés).

**Licence MVTec AD** : CC BY-NC-SA 4.0 (usage non commercial). Les images du jeu de données et les patchs générés ne sont pas redistribués (voir `DATA_CARD.md`).

## Méthode

### Générateur
- Entrée du U-Net : concaténation `[y_t (3), x (3), m (1)]` = 7 canaux. Prédiction du bruit.
- Calendrier cosinus, T = 1000 ; échantillonnage DDIM, 50 pas, eta = 0.
- U-Net de 13,7 M de paramètres (base 64, multiplicateurs (1, 2, 2, 4), attention à partir du niveau 2).
- Entraînement : 10 000 pas, batch 64, lr 2e-4, AdamW, fp16, EMA 0,999 (le modèle brut est utilisé pour toutes les évaluations), graine 0.

### Variantes du générateur (ablation)

| Variante | Perte |
|---|---|
| A | MSE sur le bruit |
| B | A + L1 hors masque (`lam_pres = 1.0`, sur l'estimation de x0 bornée) |
| C | B + poids 5 dans le masque (`w_in = 5.0`) |

Les trois variantes partagent le budget, la graine d'initialisation et les images d'entraînement ; les patchs et les défauts procéduraux sont tirés au hasard à chaque entraînement.

**Variante retenue : B**, qui a la plus faible erreur hors masque sur la validation dans les deux catégories. Les seuils du taux de succès (0,06 hors masque, 0,10 dans le masque) ont été choisis **après** une première observation des résultats du cuir ; le choix de B n'en dépend pas.

### Défauts procéduraux
- Deux familles de masques : **fines** (traits) et **taches** (blobs). Mêmes opérateurs et paramètres pour les deux catégories.
- Quatre modes d'apparence : assombrir, éclaircir, teinter, texture (la modification reste strictement dans le masque).
- Paramètres complets : `configs/procedural_params.json`.

### Segmenteur
- Petit U-Net (0,488 M de paramètres), perte BCE + Dice, 6000 pas, batch 64, lr 1e-3, AdamW, cosinus.
- **3 graines** (0, 1, 2), même budget, banques de 12 000 triplets par catégorie, 50 % d'exemples sains.

| Condition | Source des défauts positifs |
|---|---|
| S-A | procéduraux |
| S-B | procéduraux + augmentations classiques (miroirs, rotations de 90°, contraste, luminosité, bruit) |
| S-C | 50 % générés par B, 50 % procéduraux |
| S-C2 | 100 % générés par B |
| S-D | S-C + les augmentations de S-B |

Les défauts générés par B sont recollés **dans le masque seulement**.

### Test
- Fenêtre glissante 64 px, pas 32, sur images 256×256 ; masques redimensionnés en plus proche voisin.
- IoU rapporté avec deux seuils : 0,5 fixe, et un seuil par segmenteur choisi sur 1000 patchs de validation à défaut procédural. Aucun réglage sur le test.

## Résultats

### Générateur (240 patchs de validation, masques mixtes)

Écarts mesurés sur des images normalisées dans [-1, 1] (échelle 0 à 2).

| Catégorie | Variante | Succès | Hors masque (↓) | Dans masque | LPIPS |
|---|---|---|---|---|---|
| leather | A | 17,1 % | 0,0983 | 0,5022 | 0,2186 |
| leather | **B** | **93,8 %** | **0,0397** | 0,3740 | 0,1689 |
| leather | C | 66,7 % | 0,0487 | 0,3191 | 0,1839 |
| tile | A | 24,6 % | 0,1356 | 0,6478 | 0,1481 |
| tile | **B** | 99,2 % | **0,0308** | 0,3553 | 0,0937 |
| tile | C | 99,6 % | 0,0347 | 0,3747 | 0,0860 |
| tile | B, graine 1 | 93,3 % | 0,0380 | 0,3459 | 0,0795 |

Diversité de référence des défauts procéduraux (LPIPS) : 0,2319 (leather), 0,1319 (tile).

### Segmenteurs sur de vrais défauts (moyenne ± écart-type sur 3 graines)

| Catégorie | Segmenteur | IoU (seuil 0,5) | IoU (seuil validation) | AUROC pixel |
|---|---|---|---|---|
| leather | S-A | 0,343 ± 0,010 | 0,355 | 0,853 ± 0,020 |
| leather | S-B | **0,411 ± 0,017** | 0,336 | **0,927 ± 0,053** |
| leather | S-C | 0,369 ± 0,003 | 0,382 | 0,808 ± 0,065 |
| leather | S-C2 | 0,308 ± 0,017 | 0,323 | 0,736 ± 0,059 |
| leather | S-D | 0,385 ± 0,035 | **0,435** | 0,915 ± 0,032 |
| tile | S-A | 0,410 ± 0,042 | 0,438 | 0,868 ± 0,028 |
| tile | S-B | 0,335 ± 0,023 | 0,387 | 0,879 ± 0,044 |
| tile | S-C | **0,478 ± 0,028** | **0,510** | **0,925 ± 0,021** |
| tile | S-C2 | 0,250 ± 0,053 | 0,296 | 0,661 ± 0,061 |
| tile | S-D | 0,361 ± 0,017 | 0,414 | 0,895 ± 0,048 |

### Lecture
- **Tuile** : mélanger 50 % de défauts générés aux défauts procéduraux améliore la détection (S-C contre S-A : +0,069 [+0,044 ; +0,093]), avec les deux graines du générateur.
- **Cuir** : effet mitigé. S-C gagne peu en IoU sur S-A (+0,026) et perd en AUROC pixel (0,808 contre 0,853). Le meilleur segmenteur dépend du seuil.
- **Additivité** : sur la tuile, augmentations et défauts générés ne s'additionnent pas ; sur le cuir, la réponse dépend du seuil.
- **S-C2** : remplacer tous les défauts procéduraux dégrade les résultats.
- **Seconde graine (tuile)** : le gain d'IoU de S-C est retrouvé ; le gain d'AUROC pixel est plus faible (+0,018 contre +0,057) et S-D ne dépasse plus S-B.

### Contrôles
- **Fuites** : aucun fichier identique (MD5) entre entraînement, validation et test ; aucun doublon interne à l'entraînement.
- **Mémorisation** : distance au plus proche voisin en espace de caractéristiques (AlexNet de LPIPS, 1 − cos), seuil fixé sur la validation (1er percentile). Quasi-doublons du générateur B : 0,1 %, contre 1 % pour la référence.

## Limites
- Deux graines de générateur sur la tuile seulement, une seule sur le cuir.
- La validation ne contient que des défauts procéduraux, bien plus faciles que les vrais : le seuil qui en découle est mal déterminé.
- Petites validations (24 et 23 images).
- Les défauts générés sont plus contrastés que les vrais, sans relief ; leurs bords suivent exactement le masque.
- Les défauts fins ou en relief restent mal segmentés.
- Les explications des différences entre variantes sont des hypothèses non testées.

## Reproduction

1. Ouvrir le notebook du projet dans Google Colab avec un GPU.
2. Placer MVTec AD (leather et tile) dans `industryguard/data/mvtec.zip` sur Drive (non fourni, voir licence) et les partitions dans `industryguard/splits/splits_v1.json`.
3. Exécuter les cellules dans l'ordre :

| Cellule | Contenu |
|---|---|
| 1 à 4 | Configuration, affichage, défauts procéduraux, patchs |
| 5, 6 | U-Net du générateur, diffusion et pertes |
| 7a, 7b | Entraînement des variantes A, B, C |
| 8, 8b, 8c | Évaluation du générateur |
| 9 | Banques de défauts procéduraux et générés |
| 10 à 12 | Segmenteurs S-A, S-B, S-C : entraînement, test, métriques |
| 13 à 15 | S-C2 |
| 16 à 22 | Mémorisation, échecs, export, fuites, figure, tableaux |
| 23 à 25 | S-D et additivité |
| 26 à 28 | Seuil réglé sur la validation |
| 29 | Comparaison visuelle |
| 30 à 32 | Seconde graine du générateur (tuile) |
| 33 | Analyse des échecs avec S-D |

Les entraînements, banques et cartes déjà présents sur Drive sont détectés et sautés (« reprise au pas 10000 », « déjà fait »). Après un redémarrage de Colab, relancer d'abord les cellules de définitions.

Graines : générateur 0 (et 1 pour B sur la tuile) ; banques 1234 ; validation du seuil 555 ; segmenteurs 0, 1, 2. Les patchs d'entraînement du générateur sont tirés sans graine : un nouvel entraînement donne des résultats proches, pas identiques.

## Temps de calcul (NVIDIA T4, Google Colab)

| Étape | Durée approximative |
|---|---|
| Générateur (10 000 pas) | environ 53 min chacun, 6 entraînements |
| Banque de défauts générés (12 000 patchs) | environ 33 min par catégorie |
| Segmenteur (6000 pas) | environ 6 min chacun, 30 entraînements, plus 6 pour la seconde graine |
| Seconde graine du générateur | environ 45 min d'entraînement et 33 min de génération |

## methodes 
- Bibliothèques : PyTorch, OpenCV, NumPy, pandas, Matplotlib, LPIPS (réseau AlexNet préentraîné, utilisé **uniquement pour l'évaluation**).
- Méthodes : DDPM (Ho et al., 2020), calendrier cosinus (Nichol et Dhariwal, 2021), DDIM (Song et al., 2021), U-Net ; recollage inspiré de RePaint (Lugmayr et al., 2022).
- Aucun code n'a été copié depuis un dépôt externe.

## Poids
Points de contrôle (générateurs et segmenteurs) : https://drive.google.com/drive/folders/173eW3CzzwuY3TNDaaKxW9k7IAiH2NJrM?usp=drive_link

## Licence
Code : MIT. Données : voir la licence de MVTec AD (CC BY-NC-SA 4.0).

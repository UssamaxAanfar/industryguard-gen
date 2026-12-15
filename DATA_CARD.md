# Fiche de données : défauts générés IndustryGuard Gen

## Résumé
Échantillon de patchs 64×64 de textures industrielles (cuir, tuile) où un défaut a été généré par un modèle de diffusion conditionnel (variante B) à l'intérieur d'un masque binaire. Le reste du patch est celui de l'image saine d'origine.

## Contenu

| Catégorie | Exemples exportés | Banque complète |
|---|---|---|
| leather | 300 | 12 000 triplets |
| tile | 300 | 12 000 triplets |

Les 300 exemples sont tirés au hasard dans la banque (graine 7). Aucun filtrage sur la qualité n'est appliqué.

Organisation, par catégorie (`donnees_generees/<categorie>/`) :
- `sain/` : patch sain 64×64 (extrait d'une image d'entraînement MVTec AD) ;
- `masque/` : masque binaire 64×64 (255 = zone du défaut) ;
- `defaut_genere/` : le même patch, avec le défaut généré **dans le masque seulement** ;
- `metadonnees.csv` : une ligne par exemple.

## Métadonnées (`metadonnees.csv`)

| Champ | Sens |
|---|---|
| `fichier` | nom du fichier (identique dans les trois dossiers) |
| `categorie` | leather ou tile |
| `indice_banque` | indice de l'exemple dans la banque de 12 000 |
| `aire_masque` | fraction du patch occupée par le masque |
| `ecart_dans_masque` | écart moyen sain / généré dans le masque (**échelle 0 à 1**) |
| `ecart_hors_masque` | écart moyen hors masque (0 par construction) |
| `generateur` | B (MSE bruit + L1 hors masque) |
| `pas_entrainement` | 10 000 |
| `ddim_pas`, `eta` | 50, 0 |
| `graine_generateur`, `graine_banque` | 0, 1234 |
| `taille` | 64x64 |

Sur les 300 exemples, l'écart moyen dans le masque vaut 0,171 (cuir) et 0,174 (tuile), et l'écart hors masque 0.

## Procédé de génération
1. Les patchs sains viennent des images d'entraînement MVTec AD (`train/good`), redimensionnées à 256×256.
2. Les masques sont procéduraux, de deux familles : **fines** (traits) et **taches** ; paramètres dans `configs/procedural_params.json`.
3. Le générateur B (U-Net de 13,7 M de paramètres, DDPM entraîné de zéro, échantillonnage DDIM à 50 pas) remplit le masque avec un défaut.
4. Le défaut est **recollé dans le masque seulement** sur le patch sain d'origine.

Les défauts ne reproduisent pas des défauts réels : le générateur n'a jamais vu de vrai défaut MVTec. Il a appris à partir de défauts procéduraux (assombrir, éclaircir, teinter, texture).

## Qualité mesurée (validation, 240 patchs, masques mixtes)

Mesures faites sur la **sortie brute** du réseau, avant recollage, sur des images dans [-1, 1] (**échelle 0 à 2**). Elles ne sont donc pas comparables directement à celles de `metadonnees.csv`.

| Catégorie | Succès | Erreur hors masque | Erreur dans masque |
|---|---|---|---|
| leather | 93,8 % | 0,0397 | 0,3740 |
| tile | 99,2 % | 0,0308 | 0,3553 |

Succès = fond conservé (écart hors masque ≤ 0,06) et défaut visible (écart dans le masque ≥ 0,10). Ces seuils ont été choisis après observation des résultats du cuir.

Mémorisation : 0,1 % de quasi-doublons avec l'entraînement, contre 1 % pour la référence procédurale (seuil fixé sur la validation).

## Usages prévus
- Étudier si des défauts synthétiques aident à entraîner un segmenteur de défauts industriels.
- Illustrer le comportement du générateur.

## Usages non prévus
- Substituer ces images à de vrais défauts pour évaluer un système de contrôle qualité.
- Tout usage commercial (voir licence).

## Limites et biais connus
- Les défauts sont plus contrastés et plus colorés (blanc, noir, violet, rose) que les vrais défauts MVTec, et sans relief.
- Les bords du défaut suivent exactement le masque, ce qui peut donner un indice facile à reconnaître pour un segmenteur.
- Les masques fins donnent des défauts moins variés que les taches.
- Deux textures seulement. L'export vient du générateur de la graine 0 ; une seconde graine, entraînée sur la tuile, donne un taux de succès plus faible (93,3 %).
- Remplacer tous les défauts procéduraux par ces défauts a dégradé la segmentation de vrais défauts (S-C2) ; un mélange à 50 % a aidé sur la tuile, avec un effet mitigé sur le cuir.

## Licence et redistribution
Les patchs contiennent des textures de MVTec AD, sous licence CC BY-NC-SA 4.0 (usage non commercial, partage dans les mêmes conditions, attribution). Ce jeu n'est pas publié dans le dépôt du code et ne doit pas être redistribué sans respecter cette licence.

Référence : Bergmann et al., « MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection », CVPR 2019.

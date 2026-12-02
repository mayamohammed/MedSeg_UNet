# Rapport expérimental — brouillon à compléter

## Objectif

Segmenter les polypes du jeu Kvasir-SEG avec U-Net.

## Protocole

Partition fixe, images RGB, résolution 128 × 128,
redimensionnement avec conservation des proportions,
perte BCE + Dice, Adam, graine 42.
Maximum 50 époques et patience de 10 époques.

Deux modèles sont comparés sur la validation.
Le meilleur est sélectionné avant l'évaluation du test.

L'augmentation utilise des symétries horizontales
et des rotations par multiples de 90 degrés.

## Comparaison sur la validation

- baseline — meilleur Dice de validation 0.7224
- augmentation — meilleur Dice de validation 0.6784

## Résultats sur le test

Modèle sélectionné — baseline

- dice — 0.7342, 0 valeurs indéfinies.
- iou — 0.6276, 0 valeurs indéfinies.
- hd95 — 100.7826, 0 valeurs indéfinies.
- sensibilite — 0.7545, 0 valeurs indéfinies.
- specificite — 0.9615, 0 valeurs indéfinies.

## Taille et contraste

La taille correspond à la proportion annotée.
Le contraste correspond à la différence absolue
de luminosité moyenne entre la cible et une
couronne extérieure de 5 pixels.
Interpréter la figure test/taille_contraste.png.

## Revue de 20 échecs

Compléter test/failure_review.csv en examinant
les cinq planches erreurs_01.png à erreurs_05.png.
Les observations précédentes sur la validation
restent associées à leur ancien modèle.

## Limites

Partition par image avec regroupement des doublons exacts. L'indépendance entre patients reste à vérifier.

HD95 est mesuré en pixels à la résolution originale.
Un seul masque vide rend HD95 indéfini.
Ces valeurs sont comptées séparément.
Les performances dépendent de cette partition
et doivent être interprétées avec cette limite.

## Travail de rédaction restant

Développer l'architecture, interpréter les courbes,
insérer les figures, discuter les erreurs et citer
les sources pour finaliser les 10 pages demandées.
Préparer la démonstration et vérifier l'interface.
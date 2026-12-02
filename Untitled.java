python - <<'PY'
import csv
import os
from pathlib import Path

chemin = Path(
    "runs/baseline_10ep/validation/failure_review.csv"
)

observations = {
    "1": (
        "Mauvaise localisation",
        "Prédiction centrale ; régions annotées surtout à gauche et en bas.",
    ),
    "2": (
        "Débordement et cible oubliée",
        "Grande région prédite ; petite région annotée plus basse.",
    ),
    "3": (
        "Mauvaise localisation",
        "Annotation en haut à droite ; prédiction principalement centrale.",
    ),
    "4": (
        "Faux positifs et petites cibles oubliées",
        "Deux petites régions annotées peu retrouvées ; grande zone centrale prédite.",
    ),
}

with chemin.open(encoding="utf-8", newline="") as fichier:
    lecteur = csv.DictReader(fichier)
    colonnes = lecteur.fieldnames
    lignes = list(lecteur)

for ligne in lignes:
    if ligne["rang"] in observations:
        cause, commentaire = observations[ligne["rang"]]
        ligne["cause_observee"] = cause
        ligne["commentaire"] = commentaire

temporaire = chemin.with_suffix(".tmp")

with temporaire.open("w", encoding="utf-8", newline="") as fichier:
    redacteur = csv.DictWriter(fichier, fieldnames=colonnes)
    redacteur.writeheader()
    redacteur.writerows(lignes)

os.replace(temporaire, chemin)

print("Observations des rangs 1 à 4 enregistrées.")
PY
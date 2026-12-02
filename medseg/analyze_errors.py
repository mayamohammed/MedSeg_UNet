import csv
from pathlib import Path


def preparer_analyse():
    dossier = Path("runs/baseline_10ep/validation")
    source = dossier / "metrics.csv"
    destination = dossier / "failure_review.csv"

    if destination.exists():
        raise FileExistsError(
            f"{destination} existe déjà. "
            "Il est conservé pour protéger tes annotations."
        )

    with source.open(encoding="utf-8", newline="") as fichier:
        resultats = list(csv.DictReader(fichier))

    if not resultats:
        raise ValueError("Le fichier de métriques est vide.")

    resultats.sort(key=lambda ligne: float(ligne["dice"]))
    cas_difficiles = resultats[:20]

    colonnes = [
        "rang",
        "id",
        "dice",
        "iou",
        "hd95",
        "sensibilite",
        "specificite",
        "cause_observee",
        "commentaire",
    ]

    with destination.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as fichier:
        redacteur = csv.DictWriter(
            fichier,
            fieldnames=colonnes,
        )
        redacteur.writeheader()

        for rang, resultat in enumerate(cas_difficiles, start=1):
            redacteur.writerow({
                "rang": rang,
                **resultat,
                "cause_observee": "",
                "commentaire": "",
            })

            print(
                f"{rang:02d} | "
                f"{resultat['id']} | "
                f"Dice : {float(resultat['dice']):.4f}"
            )

    print(f"\nTableau enregistré dans {destination}")
    print("Les causes doivent être renseignées après inspection visuelle.")


if __name__ == "__main__":
    preparer_analyse()
    
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PolypDataset
from .metrics import calculer_metriques
from .model import UNet


def evaluer_validation():
    experience = Path("runs/baseline_10ep")
    destination = experience / "validation"
    destination.mkdir(parents=True, exist_ok=True)

    configuration = json.loads(
        (experience / "config.json").read_text(encoding="utf-8")
    )

    partition = json.loads(
        (experience / "partition.json").read_text(encoding="utf-8")
    )

    sauvegarde = torch.load(
        experience / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    modele = UNet(base=sauvegarde["base"])
    modele.load_state_dict(sauvegarde["model"])
    modele.eval()

    exemples = partition["splits"]["validation"]

    donnees = PolypDataset(
        racine=configuration["data"],
        exemples=exemples,
        taille=sauvegarde["size"],
    )

    chargeur = DataLoader(
        donnees,
        batch_size=configuration["batch"],
        shuffle=False,
        num_workers=0,
    )

    resultats = []
    position = 0

    print(
        f"Évaluation de {len(donnees)} images de validation "
        f"avec le modèle de l'époque {sauvegarde['epoch']}.",
        flush=True,
    )

    with torch.inference_mode():
        for images, masques in chargeur:
            probabilites = modele(images).sigmoid()
            predictions = (
                probabilites[:, 0] >= sauvegarde["threshold"]
            ).numpy()

            references = (masques[:, 0] >= 0.5).numpy()

            for prediction, reference in zip(
                predictions,
                references,
            ):
                metriques = calculer_metriques(
                    prediction,
                    reference,
                )

                resultats.append({
                    "id": exemples[position]["id"],
                    **metriques,
                })

                position += 1

            print(
                f"Images évaluées : {position}/{len(donnees)}",
                flush=True,
            )

    chemin_csv = destination / "metrics.csv"

    with chemin_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as fichier:
        colonnes = [
            "id",
            "dice",
            "iou",
            "hd95",
            "sensibilite",
            "specificite",
        ]

        redacteur = csv.DictWriter(
            fichier,
            fieldnames=colonnes,
        )

        redacteur.writeheader()
        redacteur.writerows(resultats)

    resume = {
        "ensemble": "validation",
        "nombre_images": len(resultats),
        "epoque_modele": sauvegarde["epoch"],
        "seuil": sauvegarde["threshold"],
        "resolution": sauvegarde["size"],
        "hd95_unite": "pixels sur les masques prétraités",
        "limitation_partition": partition.get("limitation"),
        "metriques": {},
    }

    for nom in [
        "dice",
        "iou",
        "hd95",
        "sensibilite",
        "specificite",
    ]:
        valeurs = [
            ligne[nom]
            for ligne in resultats
            if ligne[nom] is not None
        ]

        moyenne = (
            float(np.mean(valeurs))
            if valeurs
            else None
        )

        ecart_type = (
            float(np.std(valeurs))
            if valeurs
            else None
        )

        resume["metriques"][nom] = {
            "moyenne": moyenne,
            "ecart_type": ecart_type,
            "nombre_valides": len(valeurs),
            "nombre_indefinies": len(resultats) - len(valeurs),
        }

    chemin_resume = destination / "summary.json"

    chemin_resume.write_text(
        json.dumps(
            resume,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nRésultats moyens sur la validation")

    for nom, valeurs in resume["metriques"].items():
        moyenne = valeurs["moyenne"]
        texte = (
            f"{moyenne:.4f}"
            if moyenne is not None
            else "indéfinie"
        )

        print(
            f"{nom} : {texte} "
            f"({valeurs['nombre_indefinies']} valeurs indéfinies)"
        )

    print(f"\nRésultats enregistrés dans {destination}")


if __name__ == "__main__":
    evaluer_validation()
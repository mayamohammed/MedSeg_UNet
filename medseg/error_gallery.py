import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import PolypDataset
from .model import UNet


def creer_planches():
    experience = Path("runs/baseline_10ep")
    dossier = experience / "validation"

    with (dossier / "failure_review.csv").open(
        encoding="utf-8", newline=""
    ) as fichier:
        cas = list(csv.DictReader(fichier))

    if not cas:
        raise ValueError("La liste des cas difficiles est vide.")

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
    positions = {
        exemple["id"]: index
        for index, exemple in enumerate(exemples)
    }

    donnees = PolypDataset(
        racine=configuration["data"],
        exemples=exemples,
        taille=sauvegarde["size"],
    )

    destination = dossier / "error_gallery"
    destination.mkdir(parents=True, exist_ok=True)

    couleur = np.array([0.0, 0.85, 0.55])

    with torch.inference_mode():
        for debut in range(0, len(cas), 4):
            groupe = cas[debut:debut + 4]

            figure, axes = plt.subplots(
                len(groupe),
                4,
                figsize=(14, 3.5 * len(groupe)),
                squeeze=False,
            )

            for ligne, exemple in enumerate(groupe):
                identifiant = exemple["id"]
                image, reference = donnees[positions[identifiant]]

                probabilites = modele(image.unsqueeze(0)).sigmoid()
                prediction = (
                    probabilites[0, 0] >= sauvegarde["threshold"]
                ).numpy()

                image = image.permute(1, 2, 0).numpy()
                reference = reference[0].numpy()

                superposition = image.copy()
                superposition[prediction] = (
                    0.55 * superposition[prediction]
                    + 0.45 * couleur
                )

                axes[ligne, 0].imshow(image)
                axes[ligne, 1].imshow(
                    reference, cmap="gray", vmin=0, vmax=1
                )
                axes[ligne, 2].imshow(
                    prediction, cmap="gray", vmin=0, vmax=1
                )
                axes[ligne, 3].imshow(superposition)

                axes[ligne, 0].set_title(
                    f"Rang {exemple['rang']} — "
                    f"Dice {float(exemple['dice']):.3f}\n"
                    f"{identifiant}",
                    fontsize=8,
                )
                axes[ligne, 1].set_title("Référence")
                axes[ligne, 2].set_title("Prédiction")
                axes[ligne, 3].set_title("Superposition")

                for axe in axes[ligne]:
                    axe.axis("off")

            numero = debut // 4 + 1
            figure.suptitle(
                f"Cas difficiles de validation — planche {numero}"
            )
            figure.tight_layout(rect=(0, 0, 1, 0.96))

            chemin = destination / f"planche_{numero:02d}.png"
            figure.savefig(chemin, dpi=150)
            plt.close(figure)

            print(f"Planche enregistrée : {chemin}")


if __name__ == "__main__":
    creer_planches()

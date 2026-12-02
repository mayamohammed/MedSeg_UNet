import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from .data import PolypDataset
from .model import UNet


def visualiser_predictions():
    dossier = Path("runs/baseline_10ep")

    sauvegarde = torch.load(
        dossier / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    modele = UNet(base=sauvegarde["base"])
    modele.load_state_dict(sauvegarde["model"])
    modele.eval()

    # Utiliser la partition conservée avec cette expérience.
    partition = json.loads(
        (dossier / "partition.json").read_text(encoding="utf-8")
    )

    configuration = json.loads(
        (dossier / "config.json").read_text(encoding="utf-8")
    )

    donnees = PolypDataset(
        racine=configuration["data"],
        exemples=partition["splits"]["validation"],
        taille=sauvegarde["size"],
    )

    nombre = min(4, len(donnees))

    figure, axes = plt.subplots(
        nombre,
        4,
        figsize=(14, 3 * nombre),
        squeeze=False,
    )

    with torch.inference_mode():
        for index in range(nombre):
            image, reference = donnees[index]

            probabilites = modele(image.unsqueeze(0)).sigmoid()
            prediction = (
                probabilites[0, 0] >= sauvegarde["threshold"]
            )

            image_affichee = image.permute(1, 2, 0).numpy()
            reference = reference[0].numpy()
            prediction = prediction.numpy()

            superposition = image_affichee.copy()
            superposition[prediction] = (
                0.55 * superposition[prediction]
                + 0.45 * torch.tensor(
                    [0.0, 0.85, 0.55]
                ).numpy()
            )

            axes[index, 0].imshow(image_affichee)
            axes[index, 1].imshow(
                reference, cmap="gray", vmin=0, vmax=1
            )
            axes[index, 2].imshow(
                prediction, cmap="gray", vmin=0, vmax=1
            )
            axes[index, 3].imshow(superposition)

            for axe in axes[index]:
                axe.axis("off")

    titres = [
        "Image préparée",
        "Masque de référence",
        "Masque prédit",
        "Superposition",
    ]

    for axe, titre in zip(axes[0], titres):
        axe.set_title(titre)

    figure.suptitle(
        f"Validation — modèle de l'époque {sauvegarde['epoch']}"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))

    destination = dossier / "validation_predictions.png"
    figure.savefig(destination, dpi=150)
    plt.close(figure)

    print(f"Planche enregistrée dans {destination}")


if __name__ == "__main__":
    visualiser_predictions()
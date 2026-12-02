from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .data import lister_fichiers


def afficher_exemples():
    racine = Path("data/kvasir-seg/Kvasir-SEG")
    images = lister_fichiers(racine / "images")
    masques = lister_fichiers(racine / "masks")

    identifiants = sorted(images.keys() & masques.keys())[:4]

    if not identifiants:
        raise ValueError("Aucune paire image-masque disponible.")

    figure, axes = plt.subplots(
        len(identifiants),
        3,
        figsize=(12, 3 * len(identifiants)),
        squeeze=False,
    )

    for ligne, identifiant in enumerate(identifiants):
        with Image.open(images[identifiant]) as fichier:
            image = np.array(fichier.convert("RGB"))

        with Image.open(masques[identifiant]) as fichier:
            masque = np.array(fichier.convert("L")) >= 128

        superposition = image.copy()
        couleur = np.array([0, 220, 140])

        superposition[masque] = (
            0.55 * image[masque] + 0.45 * couleur
        ).astype(np.uint8)

        axes[ligne, 0].imshow(image)
        axes[ligne, 1].imshow(masque, cmap="gray", vmin=0, vmax=1)
        axes[ligne, 2].imshow(superposition)

        for axe in axes[ligne]:
            axe.axis("off")

    for axe, titre in zip(
        axes[0],
        ["Image originale", "Masque de référence", "Superposition"],
    ):
        axe.set_title(titre)

    figure.tight_layout()

    destination = Path("docs/figures")
    destination.mkdir(parents=True, exist_ok=True)
    chemin = destination / "verification_annotations.png"

    figure.savefig(chemin, dpi=150)
    plt.close(figure)

    print(f"Planche enregistrée dans {chemin}")


if __name__ == "__main__":
    afficher_exemples()
    
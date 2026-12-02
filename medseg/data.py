from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def lister_fichiers(dossier):
    """Associer chaque identifiant à son fichier image."""
    dossier = Path(dossier)
    extensions = {".jpg", ".jpeg", ".png"}

    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {dossier}")

    fichiers = {}

    for chemin in sorted(dossier.iterdir()):
        if not chemin.is_file():
            continue

        if chemin.suffix.lower() not in extensions:
            continue

        if chemin.stem in fichiers:
            raise ValueError(
                f"Identifiant en double dans {dossier} : {chemin.stem}"
            )

        fichiers[chemin.stem] = chemin

    return fichiers


def verifier_donnees(racine):
    """Vérifier les associations, la lecture et les dimensions."""
    racine = Path(racine)

    images = lister_fichiers(racine / "images")
    masques = lister_fichiers(racine / "masks")

    print(f"Images : {len(images)}")
    print(f"Masques : {len(masques)}")

    sans_masque = images.keys() - masques.keys()
    sans_image = masques.keys() - images.keys()

    print(f"Images sans masque : {len(sans_masque)}")
    print(f"Masques sans image : {len(sans_image)}")

    for identifiant in sorted(sans_masque):
        print(f"Masque manquant : {identifiant}")

    for identifiant in sorted(sans_image):
        print(f"Image manquante : {identifiant}")

    erreurs = []

    for identifiant in sorted(images.keys() & masques.keys()):
        try:
            with Image.open(images[identifiant]) as image:
                image.load()
                taille_image = image.size

            with Image.open(masques[identifiant]) as masque:
                masque.load()
                taille_masque = masque.size

            if taille_image != taille_masque:
                erreurs.append(
                    f"{identifiant} : dimensions différentes "
                    f"{taille_image} et {taille_masque}"
                )

        except OSError as erreur:
            erreurs.append(
                f"{identifiant} : fichier illisible — {erreur}"
            )

    for erreur in erreurs:
        print(erreur)

    if not images or sans_masque or sans_image or erreurs:
        raise ValueError(
            "Des données sont manquantes ou doivent être corrigées."
        )

    print("Vérification réussie.")


def redimensionner(element, taille, est_masque=False):
    """Conserver les proportions et compléter avec des bordures."""
    if taille < 1:
        raise ValueError("La taille doit être strictement positive.")

    largeur, hauteur = element.size
    facteur = min(taille / largeur, taille / hauteur)

    dimensions = (
        max(1, round(largeur * facteur)),
        max(1, round(hauteur * facteur)),
    )

    interpolation = Image.Resampling.BILINEAR

    if est_masque:
        interpolation = Image.Resampling.NEAREST

    element_redimensionne = element.resize(
        dimensions,
        resample=interpolation,
    )

    resultat = Image.new(
        element.mode,
        (taille, taille),
        color=0,
    )

    position = (
        (taille - dimensions[0]) // 2,
        (taille - dimensions[1]) // 2,
    )

    resultat.paste(element_redimensionne, position)

    return resultat


class PolypDataset(Dataset):
    """Charger une image et son masque pour PyTorch."""

    def __init__(self, racine, exemples, taille=256):
        if taille < 1:
            raise ValueError("La taille doit être strictement positive.")

        self.racine = Path(racine)
        self.exemples = exemples
        self.taille = taille

    def __len__(self):
        return len(self.exemples)

    def __getitem__(self, index):
        exemple = self.exemples[index]

        chemin_image = self.racine / exemple["image"]
        chemin_masque = self.racine / exemple["mask"]

        with Image.open(chemin_image) as fichier:
            image = fichier.convert("RGB")

        with Image.open(chemin_masque) as fichier:
            masque = fichier.convert("L")

        if image.size != masque.size:
            raise ValueError(
                f"Dimensions différentes pour {chemin_image.name}."
            )

        image = redimensionner(image, self.taille)

        masque = redimensionner(
            masque,
            self.taille,
            est_masque=True,
        )

        # Image RGB normalisée entre 0 et 1.
        image = np.array(image, dtype=np.float32) / 255.0

        # Le seuil élimine les valeurs intermédiaires des masques JPEG.
        masque = (np.array(masque) >= 128).astype(np.float32)

        # PyTorch attend les canaux avant la hauteur et la largeur.
        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        )

        masque = torch.from_numpy(
            masque[None, :, :].copy()
        )

        return image, masque


if __name__ == "__main__":
    verifier_donnees(
        Path("data/kvasir-seg/Kvasir-SEG")
    )
import argparse
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PolypDataset
from .losses import BCEDiceLoss
from .model import UNet


def enregistrer_json(chemin, contenu):
    temporaire = chemin.with_suffix(".tmp")

    temporaire.write_text(
        json.dumps(contenu, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    os.replace(temporaire, chemin)


def executer_phase(modele, chargeur, fonction_perte, appareil, optimiseur=None):
    entrainement = optimiseur is not None
    modele.train(entrainement)

    total_perte = 0.0
    total_dice = 0.0
    nombre_images = 0

    for images, masques in chargeur:
        images = images.to(appareil)
        masques = masques.to(appareil)

        with torch.set_grad_enabled(entrainement):
            logits = modele(images)
            perte = fonction_perte(logits, masques)

            if entrainement:
                optimiseur.zero_grad(set_to_none=True)
                perte.backward()
                optimiseur.step()

        if not torch.isfinite(perte):
            raise RuntimeError("La perte contient une valeur non finie.")

        predictions = logits.detach().sigmoid() >= 0.5
        references = masques >= 0.5

        dimensions = (1, 2, 3)

        intersection = (
            predictions & references
        ).sum(dim=dimensions).float()

        total = (
            predictions.sum(dim=dimensions)
            + references.sum(dim=dimensions)
        ).float()

        dice = torch.where(
            total > 0,
            2 * intersection / total.clamp_min(1),
            torch.ones_like(total),
        )

        taille_lot = images.shape[0]

        total_perte += perte.item() * taille_lot
        total_dice += dice.sum().item()
        nombre_images += taille_lot

    return (
        total_perte / nombre_images,
        total_dice / nombre_images,
    )


def tracer_courbes(historique, destination):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    epoques = [ligne["epoque"] for ligne in historique]

    for phase in ["train", "validation"]:
        axes[0].plot(
            epoques,
            [ligne[f"{phase}_loss"] for ligne in historique],
            label=phase,
        )

        axes[1].plot(
            epoques,
            [ligne[f"{phase}_dice"] for ligne in historique],
            label=phase,
        )

    axes[0].set(xlabel="Époque", ylabel="Perte")
    axes[1].set(xlabel="Époque", ylabel="Dice")

    for axe in axes:
        axe.legend()
        axe.grid(alpha=0.2)

    figure.tight_layout()
    figure.savefig(destination / "learning_curves.png", dpi=150)
    plt.close(figure)


def entrainer(arguments):
    if arguments.size < 32 or arguments.size % 16:
        raise ValueError(
            "La taille doit être un multiple de 16, au moins égal à 32."
        )

    if arguments.epochs < 1 or arguments.batch < 1:
        raise ValueError("Le nombre d'époques et le batch doivent être positifs.")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    partition = json.loads(
        Path(arguments.split).read_text(encoding="utf-8")
    )

    for phase in ["train", "validation"]:
        if not partition["splits"][phase]:
            raise ValueError(f"L'ensemble {phase} est vide.")

    destination = Path(arguments.output)

    # Un dossier distinct protège les expériences déjà effectuées.
    destination.mkdir(parents=True, exist_ok=False)

    appareil = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    configuration = vars(arguments).copy()
    configuration["seed"] = 42
    configuration["device"] = str(appareil)
    configuration["torch_version"] = str(torch.__version__)
    configuration["base"] = 16
    configuration["learning_rate"] = 0.001
    configuration["threshold"] = 0.5

    enregistrer_json(destination / "config.json", configuration)
    enregistrer_json(destination / "partition.json", partition)

    generateur = torch.Generator().manual_seed(42)
    chargeurs = {}

    for phase in ["train", "validation"]:
        donnees = PolypDataset(
            racine=arguments.data,
            exemples=partition["splits"][phase],
            taille=arguments.size,
        )

        chargeurs[phase] = DataLoader(
            donnees,
            batch_size=arguments.batch,
            shuffle=phase == "train",
            num_workers=0,
            generator=generateur if phase == "train" else None,
        )

    modele = UNet(base=16).to(appareil)
    fonction_perte = BCEDiceLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.001)

    meilleur_dice = -1.0
    historique = []

    print(f"Appareil : {appareil}", flush=True)
    print(
        f"Entraînement : {len(chargeurs['train'].dataset)} images",
        flush=True,
    )
    print(
        f"Validation : {len(chargeurs['validation'].dataset)} images",
        flush=True,
    )

    for epoque in range(1, arguments.epochs + 1):
        print(
            f"Début époque {epoque}/{arguments.epochs}",
            flush=True,
        )

        perte_train, dice_train = executer_phase(
            modele,
            chargeurs["train"],
            fonction_perte,
            appareil,
            optimiseur,
        )

        perte_validation, dice_validation = executer_phase(
            modele,
            chargeurs["validation"],
            fonction_perte,
            appareil,
        )

        historique.append({
            "epoque": epoque,
            "train_loss": perte_train,
            "train_dice": dice_train,
            "validation_loss": perte_validation,
            "validation_dice": dice_validation,
        })

        enregistrer_json(destination / "history.json", historique)

        if dice_validation > meilleur_dice:
            meilleur_dice = dice_validation

            sauvegarde = {
                "model": modele.state_dict(),
                "base": 16,
                "size": arguments.size,
                "epoch": epoque,
                "validation_dice": meilleur_dice,
                "threshold": 0.5,
            }

            temporaire = destination / "best.tmp"
            torch.save(sauvegarde, temporaire)
            os.replace(temporaire, destination / "best.pt")

        tracer_courbes(historique, destination)

        print(
            f"Perte train : {perte_train:.4f} | "
            f"Dice train : {dice_train:.4f} | "
            f"Perte validation : {perte_validation:.4f} | "
            f"Dice validation : {dice_validation:.4f}",
            flush=True,
        )

    print(f"Entraînement terminé. Résultats dans {destination}", flush=True)


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser()

    analyseur.add_argument(
        "--data",
        default="data/kvasir-seg/Kvasir-SEG",
    )
    analyseur.add_argument(
        "--split",
        default="splits/kvasir.json",
    )
    analyseur.add_argument("--output", required=True)
    analyseur.add_argument("--epochs", type=int, default=30)
    analyseur.add_argument("--size", type=int, default=256)
    analyseur.add_argument("--batch", type=int, default=4)

    entrainer(analyseur.parse_args())
import csv
import io
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.ndimage import binary_dilation
from torch.utils.data import DataLoader

from medseg.data import PolypDataset, redimensionner
from medseg.losses import BCEDiceLoss
from medseg.metrics import calculer_metriques
from medseg.model import UNet
from medseg.train import executer_phase, tracer_courbes


RACINE = Path("data/kvasir-seg/Kvasir-SEG")
PARTITION = Path("splits/kvasir.json")
SORTIE = Path("runs/experience_finale")
TAILLE = 128
EPOQUES = 50
PATIENCE = 10
BATCH = 4
GRAINE = 42


def enregistrer_json(chemin, contenu):
    temporaire = chemin.with_suffix(".tmp")
    temporaire.write_text(
        json.dumps(
            contenu,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    os.replace(temporaire, chemin)


class DonneesAugmentees(PolypDataset):
    def __getitem__(self, index):
        image, masque = super().__getitem__(index)

        if random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            masque = torch.flip(masque, dims=[2])

        rotations = random.randrange(4)
        image = torch.rot90(image, rotations, dims=[1, 2])
        masque = torch.rot90(masque, rotations, dims=[1, 2])

        return image, masque


def initialiser():
    random.seed(GRAINE)
    np.random.seed(GRAINE)
    torch.manual_seed(GRAINE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(GRAINE)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def entrainer(nom, partition, augmentation):
    initialiser()

    dossier = SORTIE / nom
    dossier.mkdir()

    appareil = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    classe = DonneesAugmentees if augmentation else PolypDataset

    train = classe(
        RACINE,
        partition["splits"]["train"],
        taille=TAILLE,
    )
    validation = PolypDataset(
        RACINE,
        partition["splits"]["validation"],
        taille=TAILLE,
    )

    generateur = torch.Generator().manual_seed(GRAINE)

    chargeur_train = DataLoader(
        train,
        batch_size=BATCH,
        shuffle=True,
        generator=generateur,
        num_workers=0,
    )
    chargeur_validation = DataLoader(
        validation,
        batch_size=BATCH,
        shuffle=False,
        num_workers=0,
    )

    modele = UNet(base=16).to(appareil)
    perte = BCEDiceLoss()
    optimiseur = torch.optim.Adam(
        modele.parameters(),
        lr=0.001,
    )

    meilleur = -1.0
    sans_progres = 0
    historique = []

    configuration = {
        "data": str(RACINE),
        "size": TAILLE,
        "batch": BATCH,
        "epochs_max": EPOQUES,
        "patience": PATIENCE,
        "seed": GRAINE,
        "augmentation": augmentation,
        "device": str(appareil),
        "torch_version": str(torch.__version__),
        "learning_rate": 0.001,
        "threshold": 0.5,
    }

    enregistrer_json(dossier / "config.json", configuration)
    enregistrer_json(dossier / "partition.json", partition)

    for epoque in range(1, EPOQUES + 1):
        print(
            f"\n[{nom}] Début époque {epoque}/{EPOQUES}",
            flush=True,
        )

        perte_train, dice_train = executer_phase(
            modele,
            chargeur_train,
            perte,
            appareil,
            optimiseur,
        )

        perte_val, dice_val = executer_phase(
            modele,
            chargeur_validation,
            perte,
            appareil,
        )

        historique.append({
            "epoque": epoque,
            "train_loss": perte_train,
            "train_dice": dice_train,
            "validation_loss": perte_val,
            "validation_dice": dice_val,
        })

        enregistrer_json(
            dossier / "history.json",
            historique,
        )
        tracer_courbes(historique, dossier)

        if dice_val > meilleur:
            meilleur = dice_val
            sans_progres = 0

            sauvegarde = {
                "model": modele.state_dict(),
                "base": 16,
                "size": TAILLE,
                "epoch": epoque,
                "validation_dice": meilleur,
                "threshold": 0.5,
            }

            temporaire = dossier / "best.tmp"
            torch.save(sauvegarde, temporaire)
            os.replace(temporaire, dossier / "best.pt")
        else:
            sans_progres += 1

        print(
            f"[{nom}] Dice train={dice_train:.4f} | "
            f"Dice validation={dice_val:.4f} | "
            f"Meilleur={meilleur:.4f}",
            flush=True,
        )

        if sans_progres >= PATIENCE:
            print(
                f"[{nom}] Arrêt automatique.",
                flush=True,
            )
            break

    return meilleur


def predire_original(modele, image, taille, seuil):
    preparee = redimensionner(image, taille)
    tableau = np.array(
        preparee,
        dtype=np.float32,
    ) / 255.0

    tenseur = torch.from_numpy(
        tableau.transpose(2, 0, 1).copy()
    ).unsqueeze(0)

    with torch.inference_mode():
        probabilites = (
            modele(tenseur).sigmoid()[0, 0].numpy()
        )

    largeur, hauteur = image.size
    facteur = min(taille / largeur, taille / hauteur)

    nouvelle_largeur = max(1, round(largeur * facteur))
    nouvelle_hauteur = max(1, round(hauteur * facteur))

    gauche = (taille - nouvelle_largeur) // 2
    haut = (taille - nouvelle_hauteur) // 2

    probabilites = probabilites[
        haut:haut + nouvelle_hauteur,
        gauche:gauche + nouvelle_largeur,
    ]

    probabilites = np.array(
        Image.fromarray(probabilites).resize(
            image.size,
            Image.Resampling.BILINEAR,
        )
    )

    return probabilites >= seuil


def superposer(image, masque):
    resultat = np.array(image).copy()
    couleur = np.array([0, 220, 140])

    resultat[masque] = (
        0.55 * resultat[masque] + 0.45 * couleur
    ).astype(np.uint8)

    return Image.fromarray(resultat)


def evaluer_test(nom, partition):
    dossier = SORTIE / nom

    sauvegarde = torch.load(
        dossier / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    modele = UNet(base=sauvegarde["base"])
    modele.load_state_dict(sauvegarde["model"])
    modele.eval()

    destination = SORTIE / "test"
    destination.mkdir()

    resultats = []
    exemples = partition["splits"]["test"]

    for index, exemple in enumerate(exemples, start=1):
        with Image.open(RACINE / exemple["image"]) as fichier:
            image = fichier.convert("RGB")

        with Image.open(RACINE / exemple["mask"]) as fichier:
            reference = (
                np.array(fichier.convert("L")) >= 128
            )

        prediction = predire_original(
            modele,
            image,
            sauvegarde["size"],
            sauvegarde["threshold"],
        )

        mesures = calculer_metriques(
            prediction,
            reference,
        )

        gris = np.array(
            image.convert("L"),
            dtype=np.float32,
        ) / 255.0

        voisinage = (
            binary_dilation(reference, iterations=5)
            & ~reference
        )

        contraste = None

        if reference.any() and voisinage.any():
            contraste = float(abs(
                gris[reference].mean()
                - gris[voisinage].mean()
            ))

        resultats.append({
            "id": exemple["id"],
            **mesures,
            "surface_cible": float(reference.mean()),
            "contraste": contraste,
        })

        Image.fromarray(
            prediction.astype(np.uint8) * 255
        ).save(destination / f"{exemple['id']}_mask.png")

        superposer(image, prediction).save(
            destination / f"{exemple['id']}_overlay.png"
        )

        print(
            f"[Test] {index}/{len(exemples)}",
            flush=True,
        )

    with (destination / "metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fichier:
        redacteur = csv.DictWriter(
            fichier,
            fieldnames=list(resultats[0]),
        )
        redacteur.writeheader()
        redacteur.writerows(resultats)

    resume = {
        "modele_selectionne": nom,
        "nombre_images": len(resultats),
        "hd95_unite": "pixels à la résolution originale",
        "limitation_partition": partition.get("limitation"),
        "metriques": {},
    }

    for metrique in [
        "dice", "iou", "hd95",
        "sensibilite", "specificite",
    ]:
        valeurs = [
            ligne[metrique]
            for ligne in resultats
            if ligne[metrique] is not None
        ]

        resume["metriques"][metrique] = {
            "moyenne": (
                float(np.mean(valeurs))
                if valeurs else None
            ),
            "ecart_type": (
                float(np.std(valeurs))
                if valeurs else None
            ),
            "indefinies": len(resultats) - len(valeurs),
        }

    enregistrer_json(
        destination / "summary.json",
        resume,
    )

    difficiles = sorted(
        resultats,
        key=lambda ligne: ligne["dice"],
    )[:20]

    with (destination / "failure_review.csv").open(
        "x", encoding="utf-8", newline=""
    ) as fichier:
        redacteur = csv.DictWriter(
            fichier,
            fieldnames=[
                "rang", "id", "dice",
                "cause_observee", "commentaire",
            ],
        )
        redacteur.writeheader()

        for rang, ligne in enumerate(difficiles, start=1):
            redacteur.writerow({
                "rang": rang,
                "id": ligne["id"],
                "dice": ligne["dice"],
                "cause_observee": "",
                "commentaire": "",
            })

    correspondances = {
        exemple["id"]: exemple
        for exemple in exemples
    }

    for debut in range(0, len(difficiles), 4):
        groupe = difficiles[debut:debut + 4]

        figure, axes = plt.subplots(
            len(groupe), 4,
            figsize=(14, 3.5 * len(groupe)),
            squeeze=False,
        )

        for numero, ligne in enumerate(groupe):
            exemple = correspondances[ligne["id"]]

            with Image.open(RACINE / exemple["image"]) as fichier:
                image = fichier.convert("RGB")

            with Image.open(RACINE / exemple["mask"]) as fichier:
                reference = np.array(
                    fichier.convert("L")
                ) >= 128

            with Image.open(
                destination / f"{ligne['id']}_mask.png"
            ) as fichier:
                prediction = np.array(fichier) >= 128

            elements = [
                image,
                reference,
                prediction,
                superposer(image, prediction),
            ]

            titres = [
                f"Rang {debut + numero + 1}",
                "Référence",
                f"Prédiction — Dice {ligne['dice']:.3f}",
                "Superposition",
            ]

            for axe, element, titre in zip(
                axes[numero], elements, titres
            ):
                axe.imshow(element, cmap="gray")
                axe.set_title(titre, fontsize=9)
                axe.axis("off")

        figure.tight_layout()
        figure.savefig(
            destination / f"erreurs_{debut // 4 + 1:02d}.png",
            dpi=150,
        )
        plt.close(figure)

    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4)
    )

    axes[0].scatter(
        [ligne["surface_cible"] for ligne in resultats],
        [ligne["dice"] for ligne in resultats],
        alpha=0.6,
    )
    axes[0].set(
        xlabel="Proportion de la cible",
        ylabel="Dice",
    )

    avec_contraste = [
        ligne for ligne in resultats
        if ligne["contraste"] is not None
    ]

    axes[1].scatter(
        [ligne["contraste"] for ligne in avec_contraste],
        [ligne["dice"] for ligne in avec_contraste],
        alpha=0.6,
    )
    axes[1].set(
        xlabel="Contraste local absolu",
        ylabel="Dice",
    )

    figure.tight_layout()
    figure.savefig(
        destination / "taille_contraste.png",
        dpi=150,
    )
    plt.close(figure)

    return resume


def preparer_interface():
    code = """
import io
from pathlib import Path

import streamlit as st
from PIL import Image

from terminer_projet import predire_original, superposer
from medseg.model import UNet
import torch


st.set_page_config(
    page_title="MedSeg — U-Net",
    layout="wide",
)

st.title("MedSeg — Segmentation des polypes")
st.caption("Prototype pédagogique de vision par ordinateur.")

chemin = Path("runs/experience_finale/selected_model.json")

if not chemin.exists():
    st.info("Terminer les expériences pour utiliser le modèle.")
    st.stop()

import json
selection = json.loads(chemin.read_text(encoding="utf-8"))
poids = Path(selection["checkpoint"])


@st.cache_resource
def charger(chemin, modification):
    sauvegarde = torch.load(
        chemin,
        map_location="cpu",
        weights_only=True,
    )
    modele = UNet(base=sauvegarde["base"])
    modele.load_state_dict(sauvegarde["model"])
    modele.eval()
    return modele, sauvegarde


fichier = st.file_uploader(
    "Charger une image endoscopique",
    type=["png", "jpg", "jpeg"],
)

if fichier:
    try:
        image = Image.open(fichier).convert("RGB")

        modele, sauvegarde = charger(
            str(poids),
            poids.stat().st_mtime_ns,
        )

        with st.spinner("Segmentation en cours…"):
            masque = predire_original(
                modele,
                image,
                sauvegarde["size"],
                sauvegarde["threshold"],
            )

        colonnes = st.columns(3)
        colonnes[0].image(
            image, caption="Image originale"
        )
        colonnes[1].image(
            masque.astype("uint8") * 255,
            caption="Masque prédit",
        )
        colonnes[2].image(
            superposer(image, masque),
            caption="Superposition",
        )

        tampon = io.BytesIO()
        Image.fromarray(
            masque.astype("uint8") * 255
        ).save(tampon, format="PNG")

        st.download_button(
            "Télécharger le masque",
            tampon.getvalue(),
            file_name="masque.png",
            mime="image/png",
        )

    except (OSError, RuntimeError, ValueError) as erreur:
        st.error(str(erreur))
"""

    chemin = Path("app_final.py")

    if chemin.exists():
        raise FileExistsError(
            "app_final.py existe déjà."
        )

    chemin.write_text(
        code.strip() + "\n",
        encoding="utf-8",
    )


def preparer_rapport(comparaison, resume):
    docs = Path("docs")
    docs.mkdir(exist_ok=True)

    lignes = [
        "# Rapport expérimental — brouillon à compléter",
        "",
        "## Objectif",
        "",
        "Segmenter les polypes du jeu Kvasir-SEG avec U-Net.",
        "",
        "## Protocole",
        "",
        "Partition fixe, images RGB, résolution 128 × 128,",
        "redimensionnement avec conservation des proportions,",
        "perte BCE + Dice, Adam, graine 42.",
        "Maximum 50 époques et patience de 10 époques.",
        "",
        "Deux modèles sont comparés sur la validation.",
        "Le meilleur est sélectionné avant l'évaluation du test.",
        "",
        "L'augmentation utilise des symétries horizontales",
        "et des rotations par multiples de 90 degrés.",
        "",
        "## Comparaison sur la validation",
        "",
    ]

    for nom, valeur in comparaison.items():
        lignes.append(
            f"- {nom} — meilleur Dice de validation {valeur:.4f}"
        )

    lignes.extend([
        "",
        "## Résultats sur le test",
        "",
        f"Modèle sélectionné — {resume['modele_selectionne']}",
        "",
    ])

    for nom, valeurs in resume["metriques"].items():
        moyenne = valeurs["moyenne"]
        texte = (
            f"{moyenne:.4f}"
            if moyenne is not None
            else "indéfinie"
        )
        lignes.append(
            f"- {nom} — {texte}, "
            f"{valeurs['indefinies']} valeurs indéfinies."
        )

    lignes.extend([
        "",
        "## Taille et contraste",
        "",
        "La taille correspond à la proportion annotée.",
        "Le contraste correspond à la différence absolue",
        "de luminosité moyenne entre la cible et une",
        "couronne extérieure de 5 pixels.",
        "Interpréter la figure test/taille_contraste.png.",
        "",
        "## Revue de 20 échecs",
        "",
        "Compléter test/failure_review.csv en examinant",
        "les cinq planches erreurs_01.png à erreurs_05.png.",
        "Les observations précédentes sur la validation",
        "restent associées à leur ancien modèle.",
        "",
        "## Limites",
        "",
        str(resume["limitation_partition"]),
        "",
        "HD95 est mesuré en pixels à la résolution originale.",
        "Un seul masque vide rend HD95 indéfini.",
        "Ces valeurs sont comptées séparément.",
        "Les performances dépendent de cette partition",
        "et doivent être interprétées avec cette limite.",
        "",
        "## Travail de rédaction restant",
        "",
        "Développer l'architecture, interpréter les courbes,",
        "insérer les figures, discuter les erreurs et citer",
        "les sources pour finaliser les 10 pages demandées.",
        "Préparer la démonstration et vérifier l'interface.",
    ])

    (docs / "rapport_experimental_brouillon.md").write_text(
        "\n".join(lignes),
        encoding="utf-8",
    )


def main():
    if SORTIE.exists():
        raise FileExistsError(
            f"{SORTIE} existe déjà. "
            "Choisir un autre dossier SORTIE dans le script."
        )

    if Path("app_final.py").exists():
        raise FileExistsError(
            "app_final.py existe déjà. "
            "Choisir un autre nom pour préserver ce fichier."
        )

    partition = json.loads(
        PARTITION.read_text(encoding="utf-8")
    )

    for ensemble in ["train", "validation", "test"]:
        if not partition["splits"][ensemble]:
            raise ValueError(
                f"L'ensemble {ensemble} est vide."
            )

    SORTIE.mkdir(parents=True)
    preparer_interface()

    comparaison = {}

    comparaison["baseline"] = entrainer(
        "baseline", partition, augmentation=False
    )

    comparaison["augmentation"] = entrainer(
        "augmentation", partition, augmentation=True
    )

    enregistrer_json(
        SORTIE / "comparison.json",
        comparaison,
    )

    meilleur_nom = max(
        comparaison,
        key=comparaison.get,
    )

    enregistrer_json(
        SORTIE / "selected_model.json",
        {
            "nom": meilleur_nom,
            "checkpoint": str(
                SORTIE / meilleur_nom / "best.pt"
            ),
            "selection": "meilleur Dice de validation",
        },
    )

    resume = evaluer_test(meilleur_nom, partition)
    preparer_rapport(comparaison, resume)

    print("\nExpériences et exports terminés.", flush=True)
    print(
        json.dumps(resume, ensure_ascii=False, indent=2),
        flush=True,
    )
    print(
        "\nInterface : streamlit run app_final.py",
        flush=True,
    )
    print(
        "Compléter la revue des 20 cas et le brouillon du rapport.",
        flush=True,
    )


if __name__ == "__main__":
    main()

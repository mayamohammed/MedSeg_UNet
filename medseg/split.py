import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

from .data import lister_fichiers


def creer_partition(racine, destination, fichier_patients=None):
    if destination.exists():
        raise ValueError(
            "La partition existe déjà. Elle est conservée pour "
            "garder les mêmes ensembles pendant les expériences."
        )

    images = lister_fichiers(racine / "images")
    masques = lister_fichiers(racine / "masks")

    if not images or images.keys() != masques.keys():
        raise ValueError("Les images et les masques doivent correspondre.")

    identifiants = sorted(images)
    patients = {}

    if fichier_patients:
        with fichier_patients.open(
            encoding="utf-8-sig", newline=""
        ) as fichier:
            for ligne in csv.DictReader(fichier):
                patients[ligne["id"]] = ligne["patient_id"]

        if any(not patients.get(nom) for nom in identifiants):
            raise ValueError(
                "Le CSV doit donner un patient pour chaque image."
            )

    parents = {nom: nom for nom in identifiants}

    def trouver(nom):
        while parents[nom] != nom:
            parents[nom] = parents[parents[nom]]
            nom = parents[nom]
        return nom

    groupes_connus = {}

    for nom in identifiants:
        with Image.open(images[nom]) as fichier:
            image = fichier.convert("RGB")
            contenu = str(image.size).encode() + image.tobytes()
            empreinte = hashlib.sha256(contenu).hexdigest()

        criteres = [("image", empreinte)]

        if patients:
            criteres.append(("patient", patients[nom]))

        for critere in criteres:
            if critere in groupes_connus:
                premier = groupes_connus[critere]
                parents[trouver(nom)] = trouver(premier)

            groupes_connus[critere] = nom

    groupes = {}

    for nom in identifiants:
        groupes.setdefault(trouver(nom), []).append(nom)

    groupes = list(groupes.values())

    if len(groupes) < 3:
        raise ValueError("Au moins trois groupes sont nécessaires.")

    random.Random(42).shuffle(groupes)

    fin_train = min(
        len(groupes) - 2,
        max(1, round(len(groupes) * 0.70)),
    )
    fin_validation = min(
        len(groupes) - 1,
        max(fin_train + 1, round(len(groupes) * 0.85)),
    )

    ensembles = {
        "train": groupes[:fin_train],
        "validation": groupes[fin_train:fin_validation],
        "test": groupes[fin_validation:],
    }

    partition = {}

    for ensemble, sous_groupes in ensembles.items():
        partition[ensemble] = [
            {
                "id": nom,
                "image": images[nom].relative_to(racine).as_posix(),
                "mask": masques[nom].relative_to(racine).as_posix(),
            }
            for groupe in sous_groupes
            for nom in groupe
        ]

    limitation = None

    if not patients:
        limitation = (
            "Partition par image avec regroupement des doublons exacts. "
            "L'indépendance entre patients reste à vérifier."
        )

    resultat = {
        "seed": 42,
        "patient_separation": bool(patients),
        "limitation": limitation,
        "splits": partition,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("x", encoding="utf-8") as fichier:
        json.dump(resultat, fichier, ensure_ascii=False, indent=2)

    for ensemble, exemples in partition.items():
        print(f"{ensemble} : {len(exemples)} images")

    print(f"Partition enregistrée dans {destination}")

    if limitation:
        print(limitation)


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument(
        "--patients",
        type=Path,
        help="CSV facultatif avec les colonnes id et patient_id",
    )
    arguments = analyseur.parse_args()

    creer_partition(
        racine=Path("data/kvasir-seg/Kvasir-SEG"),
        destination=Path("splits/kvasir.json"),
        fichier_patients=arguments.patients,
    )
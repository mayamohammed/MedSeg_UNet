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

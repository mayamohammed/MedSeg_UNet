import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def calculer_metriques(prediction, reference):
    """Évaluer deux masques binaires 2D de mêmes dimensions."""
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)

    if prediction.ndim != 2 or prediction.shape != reference.shape:
        raise ValueError(
            "Les deux masques doivent être 2D et de mêmes dimensions."
        )

    if prediction.size == 0:
        raise ValueError("Les masques ne peuvent pas être de taille nulle.")

    vrais_positifs = np.logical_and(prediction, reference).sum()
    faux_positifs = np.logical_and(prediction, ~reference).sum()
    faux_negatifs = np.logical_and(~prediction, reference).sum()
    vrais_negatifs = np.logical_and(~prediction, ~reference).sum()

    total_dice = (
        2 * vrais_positifs + faux_positifs + faux_negatifs
    )
    union = vrais_positifs + faux_positifs + faux_negatifs

    dice = (
        float(2 * vrais_positifs / total_dice)
        if total_dice > 0
        else 1.0
    )

    iou = (
        float(vrais_positifs / union)
        if union > 0
        else 1.0
    )

    pixels_cibles = vrais_positifs + faux_negatifs
    pixels_fond = vrais_negatifs + faux_positifs

    sensibilite = (
        float(vrais_positifs / pixels_cibles)
        if pixels_cibles > 0
        else None
    )

    specificite = (
        float(vrais_negatifs / pixels_fond)
        if pixels_fond > 0
        else None
    )

    hd95 = calculer_hd95(prediction, reference)

    return {
        "dice": dice,
        "iou": iou,
        "hd95": hd95,
        "sensibilite": sensibilite,
        "specificite": specificite,
    }


def calculer_hd95(prediction, reference):
    """Percentile 95 des distances de contours, en pixels."""
    prediction_presente = prediction.any()
    reference_presente = reference.any()

    if not prediction_presente and not reference_presente:
        return 0.0

    if not prediction_presente or not reference_presente:
        return None

    contour_prediction = prediction ^ binary_erosion(
        prediction,
        border_value=0,
    )

    contour_reference = reference ^ binary_erosion(
        reference,
        border_value=0,
    )

    distance_reference = distance_transform_edt(
        ~contour_reference
    )
    distance_prediction = distance_transform_edt(
        ~contour_prediction
    )

    distances = np.concatenate([
        distance_reference[contour_prediction],
        distance_prediction[contour_reference],
    ])

    return float(np.percentile(distances, 95))
import torch
from torch import nn


class DoubleConv(nn.Sequential):
    """Extraire des caractéristiques avec deux convolutions."""

    def __init__(self, canaux_entree, canaux_sortie):
        super().__init__(
            nn.Conv2d(
                canaux_entree,
                canaux_sortie,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(4, canaux_sortie),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                canaux_sortie,
                canaux_sortie,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(4, canaux_sortie),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """U-Net pour la segmentation binaire d'images RGB."""

    def __init__(self, base=16):
        super().__init__()

        if base < 4 or base % 4 != 0:
            raise ValueError(
                "Le nombre de canaux de base doit être "
                "un multiple de 4, supérieur ou égal à 4."
            )

        self.encodeur1 = DoubleConv(3, base)
        self.encodeur2 = DoubleConv(base, base * 2)
        self.encodeur3 = DoubleConv(base * 2, base * 4)
        self.encodeur4 = DoubleConv(base * 4, base * 8)

        self.reduction = nn.MaxPool2d(kernel_size=2)

        self.centre = DoubleConv(base * 8, base * 16)

        self.agrandir4 = nn.ConvTranspose2d(
            base * 16, base * 8, kernel_size=2, stride=2
        )
        self.decodeur4 = DoubleConv(base * 16, base * 8)

        self.agrandir3 = nn.ConvTranspose2d(
            base * 8, base * 4, kernel_size=2, stride=2
        )
        self.decodeur3 = DoubleConv(base * 8, base * 4)

        self.agrandir2 = nn.ConvTranspose2d(
            base * 4, base * 2, kernel_size=2, stride=2
        )
        self.decodeur2 = DoubleConv(base * 4, base * 2)

        self.agrandir1 = nn.ConvTranspose2d(
            base * 2, base, kernel_size=2, stride=2
        )
        self.decodeur1 = DoubleConv(base * 2, base)

        self.sortie = nn.Conv2d(
            base,
            1,
            kernel_size=1,
        )

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                "L'entrée doit avoir la forme "
                "(nombre_images, 3, hauteur, largeur)."
            )

        hauteur, largeur = image.shape[-2:]

        if (
            hauteur < 32
            or largeur < 32
            or hauteur % 16 != 0
            or largeur % 16 != 0
        ):
            raise ValueError(
                "La hauteur et la largeur doivent être "
                "des multiples de 16, supérieurs ou égaux à 32."
            )

        # Encodeur : réduction progressive de la résolution.
        niveau1 = self.encodeur1(image)
        niveau2 = self.encodeur2(self.reduction(niveau1))
        niveau3 = self.encodeur3(self.reduction(niveau2))
        niveau4 = self.encodeur4(self.reduction(niveau3))

        centre = self.centre(self.reduction(niveau4))

        # Décodeur : agrandissement et connexions de raccourci.
        resultat = self.agrandir4(centre)
        resultat = torch.cat([resultat, niveau4], dim=1)
        resultat = self.decodeur4(resultat)

        resultat = self.agrandir3(resultat)
        resultat = torch.cat([resultat, niveau3], dim=1)
        resultat = self.decodeur3(resultat)

        resultat = self.agrandir2(resultat)
        resultat = torch.cat([resultat, niveau2], dim=1)
        resultat = self.decodeur2(resultat)

        resultat = self.agrandir1(resultat)
        resultat = torch.cat([resultat, niveau1], dim=1)
        resultat = self.decodeur1(resultat)

        return self.sortie(resultat)
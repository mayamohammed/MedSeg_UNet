import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """Combiner l'entropie croisée binaire et la perte Dice."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, masques):
        perte_bce = self.bce(logits, masques)

        probabilites = torch.sigmoid(logits)

        dimensions = (1, 2, 3)
        intersection = (
            probabilites * masques
        ).sum(dim=dimensions)

        total = (
            probabilites.sum(dim=dimensions)
            + masques.sum(dim=dimensions)
        )

        epsilon = 1e-6

        dice = (
            2 * intersection + epsilon
        ) / (total + epsilon)

        perte_dice = 1 - dice.mean()

        return perte_bce + perte_dice
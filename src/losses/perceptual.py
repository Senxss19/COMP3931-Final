from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import VGG16_Weights, VGG19_Weights, vgg16, vgg19


class PerceptualLoss(nn.Module):
    """Perceptual loss with frozen VGG features."""

    def __init__(
        self,
        backbone: str = "vgg19",
        layer_ids: tuple[int, ...] = (3, 8, 17, 26),
        layer_weights: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        if backbone == "vgg16":
            net = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        elif backbone == "vgg19":
            net = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad = False

        self.layer_ids = layer_ids
        if layer_weights is None:
            self.layer_weights = [1.0 / len(layer_ids)] * len(layer_ids)
        else:
            if len(layer_weights) != len(layer_ids):
                raise ValueError("layer_weights length must match layer_ids length.")
            self.layer_weights = list(layer_weights)

        self.criterion = nn.MSELoss()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x in [-1, 1] -> [0, 1], then normalize to ImageNet statistics.
        x = (x + 1.0) * 0.5
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = self._normalize(pred)
        y = self._normalize(target)
        loss = pred.new_tensor(0.0)

        for i, layer in enumerate(self.net):
            x = layer(x)
            y = layer(y)
            if i in self.layer_ids:
                idx = self.layer_ids.index(i)
                loss = loss + self.layer_weights[idx] * self.criterion(x, y)
        return loss

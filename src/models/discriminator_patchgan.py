from __future__ import annotations

import torch
import torch.nn as nn


def disc_block(in_ch: int, out_ch: int, stride: int = 2, normalize: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=not normalize)
    ]
    if normalize:
        layers.append(nn.InstanceNorm2d(out_ch))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator."""

    def __init__(self, in_channels: int = 11, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.model = nn.Sequential(
            disc_block(in_channels, c, stride=2, normalize=False),
            disc_block(c, c * 2, stride=2),
            disc_block(c * 2, c * 4, stride=2),
            disc_block(c * 4, c * 8, stride=1),
            nn.Conv2d(c * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

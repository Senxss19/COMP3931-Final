from __future__ import annotations

import torch
import torch.nn as nn


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, normalize: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not normalize)
        ]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetGenerator(nn.Module):
    """U-Net generator for portrait restoration."""

    def __init__(self, in_channels: int = 8, out_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.down1 = DownBlock(in_channels, c, normalize=False)  # 128 -> 64
        self.down2 = DownBlock(c, c * 2)  # 64 -> 32
        self.down3 = DownBlock(c * 2, c * 4)  # 32 -> 16
        self.down4 = DownBlock(c * 4, c * 8)  # 16 -> 8
        self.down5 = DownBlock(c * 8, c * 8)  # 8 -> 4
        self.down6 = DownBlock(c * 8, c * 8)  # 4 -> 2

        self.up1 = UpBlock(c * 8, c * 8, dropout=0.5)  # 2 -> 4
        self.up2 = UpBlock(c * 16, c * 8, dropout=0.5)  # 4 -> 8
        self.up3 = UpBlock(c * 16, c * 4)  # 8 -> 16
        self.up4 = UpBlock(c * 8, c * 2)  # 16 -> 32
        self.up5 = UpBlock(c * 4, c)  # 32 -> 64
        self.up6 = nn.Sequential(
            nn.ConvTranspose2d(c * 2, out_channels, kernel_size=4, stride=2, padding=1),  # 64 -> 128
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)

        u1 = self.up1(d6)
        u2 = self.up2(torch.cat([u1, d5], dim=1))
        u3 = self.up3(torch.cat([u2, d4], dim=1))
        u4 = self.up4(torch.cat([u3, d3], dim=1))
        u5 = self.up5(torch.cat([u4, d2], dim=1))
        out = self.up6(torch.cat([u5, d1], dim=1))
        return out

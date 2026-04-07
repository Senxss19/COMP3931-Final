from __future__ import annotations

import torch
import torch.nn as nn

from src.losses.perceptual import PerceptualLoss


class RestorationLoss(nn.Module):
    """Unified GAN + L1 + perceptual loss module."""

    def __init__(
        self,
        adv_weight: float = 1.0,
        l1_weight: float = 100.0,
        perceptual_weight: float = 10.0,
        vgg_backbone: str = "vgg19",
    ) -> None:
        super().__init__()
        self.adv_weight = adv_weight
        self.l1_weight = l1_weight
        self.perceptual_weight = perceptual_weight

        self.adv_criterion = nn.BCEWithLogitsLoss()
        self.l1_criterion = nn.L1Loss()
        self.perceptual = PerceptualLoss(backbone=vgg_backbone) if perceptual_weight > 0 else None

    def discriminator_loss(self, pred_real: torch.Tensor, pred_fake: torch.Tensor) -> torch.Tensor:
        real_t = torch.ones_like(pred_real)
        fake_t = torch.zeros_like(pred_fake)
        loss_real = self.adv_criterion(pred_real, real_t)
        loss_fake = self.adv_criterion(pred_fake, fake_t)
        return 0.5 * (loss_real + loss_fake)

    def generator_loss(
        self,
        pred_fake: torch.Tensor | None,
        gen_img: torch.Tensor,
        real_img: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.adv_weight > 0:
            if pred_fake is None:
                raise ValueError("pred_fake is required when adv_weight > 0.")
            valid_t = torch.ones_like(pred_fake)
            adv = self.adv_criterion(pred_fake, valid_t)
        else:
            adv = gen_img.new_tensor(0.0)
        l1 = self.l1_criterion(gen_img, real_img)
        if self.perceptual is not None and self.perceptual_weight > 0:
            perc = self.perceptual(gen_img, real_img)
        else:
            perc = gen_img.new_tensor(0.0)
        total = self.adv_weight * adv + self.l1_weight * l1 + self.perceptual_weight * perc
        return {"total": total, "adv": adv, "l1": l1, "perceptual": perc}

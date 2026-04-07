from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def denorm_tanh(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)


def tensor_to_bgr_uint8(x: torch.Tensor) -> np.ndarray:
    # x: [3, H, W], range [-1,1] or [0,1]
    if x.ndim != 3:
        raise ValueError("Expected [C,H,W] tensor.")
    if x.min() < 0:
        x = denorm_tanh(x)
    x = (x.detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(x, cv2.COLOR_RGB2BGR)


def save_image(path: str | Path, img_bgr: np.ndarray) -> None:
    cv2.imwrite(str(path), img_bgr)


def save_triplet(
    path: str | Path,
    degraded: torch.Tensor,
    generated: torch.Tensor,
    target: torch.Tensor,
) -> None:
    a = tensor_to_bgr_uint8(degraded)
    b = tensor_to_bgr_uint8(generated)
    c = tensor_to_bgr_uint8(target)
    canvas = np.concatenate([a, b, c], axis=1)
    cv2.imwrite(str(path), canvas)

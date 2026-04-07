from __future__ import annotations

import torch
import torch.nn.functional as F


def _to_01(x: torch.Tensor) -> torch.Tensor:
    if x.min() < 0:
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    return x.clamp(0.0, 1.0)


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred01 = _to_01(pred)
    tgt01 = _to_01(target)
    mse = F.mse_loss(pred01, tgt01, reduction="none").flatten(1).mean(dim=1)
    return 10.0 * torch.log10(1.0 / (mse + eps))


def _gaussian_window(
    window_size: int,
    sigma: float,
    channel: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    w2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channel, 1, window_size, window_size).contiguous()


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    c1: float = 0.01**2,
    c2: float = 0.03**2,
) -> torch.Tensor:
    pred01 = _to_01(pred)
    tgt01 = _to_01(target)
    b, c, _, _ = pred01.shape
    window = _gaussian_window(window_size, sigma, c, pred01.device, pred01.dtype)
    padding = window_size // 2

    mu_x = F.conv2d(pred01, window, padding=padding, groups=c)
    mu_y = F.conv2d(tgt01, window, padding=padding, groups=c)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(pred01 * pred01, window, padding=padding, groups=c) - mu_x2
    sigma_y2 = F.conv2d(tgt01 * tgt01, window, padding=padding, groups=c) - mu_y2
    sigma_xy = F.conv2d(pred01 * tgt01, window, padding=padding, groups=c) - mu_xy

    num = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / (den + 1e-8)
    return ssim_map.flatten(1).mean(dim=1)


class MetricEvaluator:
    def __init__(self, device: torch.device, with_lpips: bool = True) -> None:
        self.device = device
        self.with_lpips = with_lpips
        self.lpips_model = None
        if with_lpips:
            try:
                import lpips
            except ImportError as e:
                raise ImportError("LPIPS is required. Install with `pip install lpips`.") from e
            self.lpips_model = lpips.LPIPS(net="vgg").to(device).eval()

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        # Validation metrics are computed in fp32 for numerical stability under AMP.
        pred_eval = pred.float()
        target_eval = target.float()

        p = psnr(pred_eval, target_eval).mean().item()
        s = ssim(pred_eval, target_eval).mean().item()
        if self.lpips_model is not None:
            # LPIPS expects normalized RGB in [-1,1], exactly our default tensor range.
            l = self.lpips_model(pred_eval, target_eval).mean().item()
        else:
            l = float("nan")
        return {"psnr": p, "ssim": s, "lpips": l}

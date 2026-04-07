from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import FFHQRestorationDataset
from src.losses import RestorationLoss
from src.models import PatchDiscriminator, UNetGenerator
from src.utils import CSVLogger, MetricEvaluator, ensure_dir, plot_training_curves, save_triplet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net + PatchGAN portrait restoration model.")
    parser.add_argument("--clean_root", type=str, default="dataset/thumbnails128x128")
    parser.add_argument("--dataset_mode", type=str, default="paired", choices=["dynamic", "paired"])
    parser.add_argument("--paired_root", type=str, default="dataset_prepared")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--adv_weight", type=float, default=1.0)
    parser.add_argument("--l1_weight", type=float, default=100.0)
    parser.add_argument("--perceptual_weight", type=float, default=10.0)
    parser.add_argument("--vgg_backbone", type=str, default="vgg19", choices=["vgg16", "vgg19"])
    parser.add_argument("--max_val_batches", type=int, default=40)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--run_name", type=str, default="portrait_restoration")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable_lpips", action="store_true")
    parser.add_argument("--face_prior", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(args: argparse.Namespace, device: torch.device):
    common_kwargs = dict(
        clean_root=args.clean_root,
        image_size=args.image_size,
        mode=args.dataset_mode,
        paired_root=args.paired_root,
        concat_face_prior=args.face_prior,
    )
    train_ds = FFHQRestorationDataset(split="train", random_hflip=True, **common_kwargs)
    val_ds = FFHQRestorationDataset(split="val", random_hflip=False, **common_kwargs)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train_ds) >= args.batch_size,
        persistent_workers=args.num_workers > 0,
    )
    val_num_workers = max(0, args.num_workers // 2)
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch_size // 2),
        shuffle=False,
        num_workers=val_num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=val_num_workers > 0,
    )
    return train_ds, train_loader, val_loader


@torch.no_grad()
def validate(
    model_g: UNetGenerator,
    val_loader: DataLoader,
    loss_module: RestorationLoss,
    metric_eval: MetricEvaluator,
    device: torch.device,
    use_amp: bool,
    sample_out_path: Path,
    max_batches: int = 40,
) -> dict[str, float]:
    model_g.eval()
    running_l1 = 0.0
    running_perc = 0.0
    metric_sums = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
    seen = 0
    sample_saved = False

    for step, batch in enumerate(val_loader):
        if max_batches > 0 and step >= max_batches:
            break
        cond = batch["input"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        degraded = batch["degraded"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model_g(cond)
            l1 = F.l1_loss(pred, target)
            if loss_module.perceptual is not None and loss_module.perceptual_weight > 0:
                perc = loss_module.perceptual(pred, target)
            else:
                perc = pred.new_tensor(0.0)
        m = metric_eval(pred, target)

        running_l1 += l1.item()
        running_perc += perc.item()
        for k in metric_sums:
            metric_sums[k] += m[k]
        seen += 1

        if not sample_saved:
            save_triplet(sample_out_path, degraded[0], pred[0], target[0])
            sample_saved = True

    if seen == 0:
        return {"val_l1": float("nan"), "val_perceptual": float("nan"), "val_psnr": float("nan"), "val_ssim": float("nan"), "val_lpips": float("nan")}

    out = {
        "val_l1": running_l1 / seen,
        "val_perceptual": running_perc / seen,
        "val_psnr": metric_sums["psnr"] / seen,
        "val_ssim": metric_sums["ssim"] / seen,
        "val_lpips": metric_sums["lpips"] / seen,
    }
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"

    run_dir = ensure_dir(Path(args.output_dir) / args.run_name)
    ckpt_dir = ensure_dir(run_dir / "checkpoints")
    sample_dir = ensure_dir(run_dir / "samples")
    log_dir = ensure_dir(run_dir / "logs")
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    train_ds, train_loader, val_loader = build_dataloaders(args, device)
    in_channels = int(train_ds[0]["input"].shape[0])

    model_g = UNetGenerator(in_channels=in_channels, out_channels=3).to(device)
    use_gan = args.adv_weight > 0
    model_d = PatchDiscriminator(in_channels=in_channels + 3).to(device) if use_gan else None
    loss_module = RestorationLoss(
        adv_weight=args.adv_weight,
        l1_weight=args.l1_weight,
        perceptual_weight=args.perceptual_weight,
        vgg_backbone=args.vgg_backbone,
    ).to(device)

    opt_g = torch.optim.Adam(model_g.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    opt_d = (
        torch.optim.Adam(model_d.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
        if model_d is not None
        else None
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 1
    best_lpips = float("inf")
    best_psnr = float("-inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model_g.load_state_dict(ckpt["generator"])
        if model_d is not None and ckpt.get("discriminator") is not None:
            model_d.load_state_dict(ckpt["discriminator"])
        opt_g.load_state_dict(ckpt["optimizer_g"])
        if opt_d is not None and ckpt.get("optimizer_d") is not None:
            opt_d.load_state_dict(ckpt["optimizer_d"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_lpips = float(ckpt.get("best_lpips", float("inf")))
        best_psnr = float(ckpt.get("best_psnr", float("-inf")))

    logger = CSVLogger(log_dir / "train_log.csv")
    metric_eval = MetricEvaluator(device=device, with_lpips=not args.disable_lpips)

    for epoch in range(start_epoch, args.epochs + 1):
        model_g.train()
        if model_d is not None:
            model_d.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", dynamic_ncols=True)

        sum_g_total = 0.0
        sum_g_adv = 0.0
        sum_g_l1 = 0.0
        sum_g_perc = 0.0
        sum_d = 0.0
        seen_steps = 0

        for batch in pbar:
            cond = batch["input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)

            d_loss = torch.zeros((), device=device)
            if model_d is not None and opt_d is not None:
                opt_d.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    fake = model_g(cond).detach()
                    pred_real = model_d(torch.cat([cond, target], dim=1))
                    pred_fake = model_d(torch.cat([cond, fake], dim=1))
                    d_loss = loss_module.discriminator_loss(pred_real, pred_fake)
                scaler.scale(d_loss).backward()
                scaler.step(opt_d)

            opt_g.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                fake = model_g(cond)
                pred_fake_for_g = model_d(torch.cat([cond, fake], dim=1)) if model_d is not None else None
                g_losses = loss_module.generator_loss(pred_fake_for_g, fake, target)
                g_total = g_losses["total"]
            scaler.scale(g_total).backward()
            scaler.step(opt_g)
            scaler.update()

            sum_g_total += g_total.item()
            sum_g_adv += g_losses["adv"].item()
            sum_g_l1 += g_losses["l1"].item()
            sum_g_perc += g_losses["perceptual"].item()
            sum_d += d_loss.item()
            seen_steps += 1

            pbar.set_postfix(
                g_total=f"{sum_g_total / seen_steps:.3f}",
                d_loss=f"{sum_d / seen_steps:.3f}",
            )

        val_stats = validate(
            model_g=model_g,
            val_loader=val_loader,
            loss_module=loss_module,
            metric_eval=metric_eval,
            device=device,
            use_amp=use_amp,
            sample_out_path=sample_dir / f"epoch_{epoch:03d}.png",
            max_batches=args.max_val_batches,
        )
        row = {
            "epoch": epoch,
            "train_g_total": sum_g_total / max(1, seen_steps),
            "train_g_adv": sum_g_adv / max(1, seen_steps),
            "train_g_l1": sum_g_l1 / max(1, seen_steps),
            "train_g_perceptual": sum_g_perc / max(1, seen_steps),
            "train_d_loss": sum_d / max(1, seen_steps),
            **val_stats,
        }
        logger.log(row)

        checkpoint = {
            "epoch": epoch,
            "in_channels": in_channels,
            "generator": model_g.state_dict(),
            "discriminator": model_d.state_dict() if model_d is not None else None,
            "optimizer_g": opt_g.state_dict(),
            "optimizer_d": opt_d.state_dict() if opt_d is not None else None,
            "scaler": scaler.state_dict(),
            "best_lpips": best_lpips,
            "best_psnr": best_psnr,
            "args": vars(args),
        }
        torch.save(checkpoint, ckpt_dir / "latest.pt")

        is_better = False
        if not math.isnan(row["val_lpips"]):
            is_better = row["val_lpips"] < best_lpips
        else:
            is_better = row["val_psnr"] > best_psnr

        if is_better:
            if not math.isnan(row["val_lpips"]):
                best_lpips = row["val_lpips"]
            best_psnr = row["val_psnr"]
            checkpoint["best_lpips"] = best_lpips
            checkpoint["best_psnr"] = best_psnr
            torch.save(checkpoint, ckpt_dir / "best.pt")

        print(
            f"[Epoch {epoch}] "
            f"G={row['train_g_total']:.4f}, D={row['train_d_loss']:.4f}, "
            f"PSNR={row['val_psnr']:.3f}, SSIM={row['val_ssim']:.4f}, LPIPS={row['val_lpips']:.4f}"
        )

    logger.to_json(log_dir / "train_log.json")
    plot_training_curves(log_dir / "train_log.csv", log_dir)
    print(f"Training complete. Outputs saved at: {run_dir}")


if __name__ == "__main__":
    main()

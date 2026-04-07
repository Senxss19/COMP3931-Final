from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.experiments import select_ablations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate or execute ablation training commands.")
    parser.add_argument("--python_exe", type=str, default=sys.executable)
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
    parser.add_argument("--l1_weight", type=float, default=100.0)
    parser.add_argument("--vgg_backbone", type=str, default="vgg19", choices=["vgg16", "vgg19"])
    parser.add_argument("--max_val_batches", type=int, default=40)
    parser.add_argument("--output_dir", type=str, default="outputs/ablation")
    parser.add_argument("--run_prefix", type=str, default="ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable_lpips", action="store_true")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Subset of tags: full no_face_prior no_perceptual no_gan l1_only",
    )
    parser.add_argument("--execute", action="store_true", help="Run commands directly.")
    return parser.parse_args()


def quote_for_shell(tokens: list[str]) -> str:
    out: list[str] = []
    for t in tokens:
        if any(ch.isspace() for ch in t):
            out.append(f"\"{t}\"")
        else:
            out.append(t)
    return " ".join(out)


def build_command(args: argparse.Namespace, tag: str, use_face_prior: bool, adv_w: float, perc_w: float) -> list[str]:
    run_name = f"{args.run_prefix}_{tag}"
    cmd = [
        args.python_exe,
        "train.py",
        "--clean_root",
        args.clean_root,
        "--dataset_mode",
        args.dataset_mode,
        "--paired_root",
        args.paired_root,
        "--image_size",
        str(args.image_size),
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--lr",
        str(args.lr),
        "--beta1",
        str(args.beta1),
        "--beta2",
        str(args.beta2),
        "--adv_weight",
        str(adv_w),
        "--l1_weight",
        str(args.l1_weight),
        "--perceptual_weight",
        str(perc_w),
        "--vgg_backbone",
        args.vgg_backbone,
        "--max_val_batches",
        str(args.max_val_batches),
        "--output_dir",
        args.output_dir,
        "--run_name",
        run_name,
        "--seed",
        str(args.seed),
    ]
    cmd.append("--face_prior" if use_face_prior else "--no-face_prior")
    cmd.append("--amp" if args.amp else "--no-amp")
    if args.disable_lpips:
        cmd.append("--disable_lpips")
    return cmd


def main() -> None:
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    ablations = select_ablations(args.experiments)
    commands: list[list[str]] = []

    print("Ablation plan:")
    for idx, cfg in enumerate(ablations, start=1):
        cmd = build_command(
            args=args,
            tag=cfg.tag,
            use_face_prior=cfg.use_face_prior,
            adv_w=cfg.adv_weight,
            perc_w=cfg.perceptual_weight,
        )
        commands.append(cmd)
        print(f"{idx}. [{cfg.tag}] {cfg.description}")
        print(f"   {quote_for_shell(cmd)}")

    if not args.execute:
        print("\nUse --execute to run all commands automatically.")
        return

    for idx, cmd in enumerate(commands, start=1):
        print(f"\n[{idx}/{len(commands)}] Running: {quote_for_shell(cmd)}")
        subprocess.run(cmd, check=True)

    print("\nAll ablation trainings completed.")


if __name__ == "__main__":
    main()

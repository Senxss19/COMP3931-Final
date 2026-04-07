from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd
import torch
from tqdm import tqdm

from src.data.datasets import bgr_to_tensor, list_images, load_bgr
from src.data.face_prior import FacePriorHeatmap
from src.experiments import select_ablations
from src.models import UNetGenerator
from src.utils import MetricEvaluator, ensure_dir, tensor_to_bgr_uint8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate multiple ablation checkpoints on paired test data.")
    parser.add_argument("--paired_root", type=str, default="dataset_prepared")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--runs_root", type=str, default="outputs/ablation")
    parser.add_argument("--run_prefix", type=str, default="ablation")
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Subset of tags: full no_face_prior no_perceptual no_gan l1_only",
    )
    parser.add_argument("--checkpoint_name", type=str, default="best.pt")
    parser.add_argument("--disable_lpips", action="store_true")
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images")
    parser.add_argument("--save_visuals", type=int, default=80)
    parser.add_argument("--output_dir", type=str, default="outputs/ablation_eval")
    return parser.parse_args()


def add_caption(img_bgr, text: str):
    canvas = cv2.copyMakeBorder(img_bgr, 30, 0, 0, 0, borderType=cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(canvas, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 1, cv2.LINE_AA)
    return canvas


def load_models(args: argparse.Namespace, device: torch.device):
    run_root = Path(args.runs_root)
    selected = select_ablations(args.experiments)
    loaded = []

    for cfg in selected:
        run_name = f"{args.run_prefix}_{cfg.tag}"
        ckpt_path = run_root / run_name / "checkpoints" / args.checkpoint_name
        if not ckpt_path.exists() and args.checkpoint_name != "latest.pt":
            fallback = run_root / run_name / "checkpoints" / "latest.pt"
            if fallback.exists():
                ckpt_path = fallback
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device)
        if "generator" in ckpt:
            state_dict = ckpt["generator"]
            in_channels = int(ckpt.get("in_channels", state_dict["down1.block.0.weight"].shape[1]))
        else:
            state_dict = ckpt
            in_channels = int(state_dict["down1.block.0.weight"].shape[1])

        model = UNetGenerator(in_channels=in_channels, out_channels=3).to(device).eval()
        model.load_state_dict(state_dict)
        loaded.append(
            {
                "tag": cfg.tag,
                "name": cfg.name,
                "desc": cfg.description,
                "run_name": run_name,
                "checkpoint": str(ckpt_path),
                "in_channels": in_channels,
                "model": model,
            }
        )
    return loaded


def summarize(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    summary = (
        df.groupby("model", as_index=False)
        .agg(
            psnr_mean=("psnr", "mean"),
            psnr_std=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            ssim_std=("ssim", "std"),
            lpips_mean=("lpips", "mean"),
            lpips_std=("lpips", "std"),
            n_images=("name", "count"),
        )
        .sort_values(by=["psnr_mean", "ssim_mean"], ascending=[False, False])
    )
    summary.to_csv(out_path, index=False)
    return summary


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = ensure_dir(args.output_dir)
    vis_dir = ensure_dir(output_dir / "visuals")

    degraded_dir = Path(args.paired_root) / args.split / "degraded"
    gt_dir = Path(args.paired_root) / args.split / "gt"
    names = [p.name for p in list_images(degraded_dir) if (gt_dir / p.name).exists()]
    names.sort()
    if args.max_images > 0:
        names = names[: args.max_images]
    if not names:
        raise RuntimeError(f"No paired files found in {degraded_dir} and {gt_dir}")

    models = load_models(args, device)
    metric_eval = MetricEvaluator(device=device, with_lpips=not args.disable_lpips)
    face_prior = FacePriorHeatmap()
    need_prior = any(m["in_channels"] > 3 for m in models)

    rows = []

    for i, name in enumerate(tqdm(names, desc="Ablation evaluate", dynamic_ncols=True)):
        degraded = load_bgr(degraded_dir / name, args.image_size)
        gt = load_bgr(gt_dir / name, args.image_size)
        degraded_t = bgr_to_tensor(degraded).to(device)
        gt_t = bgr_to_tensor(gt).to(device)

        deg_metric = metric_eval(degraded_t.unsqueeze(0), gt_t.unsqueeze(0))
        rows.append(
            {
                "name": name,
                "model": "Degraded Input",
                "run_name": "-",
                "checkpoint": "-",
                "psnr": deg_metric["psnr"],
                "ssim": deg_metric["ssim"],
                "lpips": deg_metric["lpips"],
            }
        )

        prior_t = None
        if need_prior:
            prior = face_prior(degraded)
            prior_t = torch.from_numpy(prior).float().to(device)

        pred_images = []
        for item in models:
            in_channels = int(item["in_channels"])
            if in_channels <= 3:
                cond = degraded_t[:in_channels].unsqueeze(0)
            else:
                if prior_t is None:
                    raise RuntimeError("Expected prior_t for in_channels > 3.")
                prior_channels = max(0, in_channels - 3)
                if prior_channels > prior_t.shape[0]:
                    raise ValueError(
                        f"Model expects {in_channels} input channels, but only {prior_t.shape[0]} prior channels are available."
                    )
                cond = torch.cat([degraded_t, prior_t[:prior_channels]], dim=0).unsqueeze(0)

            with torch.no_grad():
                pred = item["model"](cond)[0]
                metric = metric_eval(pred.unsqueeze(0), gt_t.unsqueeze(0))

            rows.append(
                {
                    "name": name,
                    "model": item["name"],
                    "run_name": item["run_name"],
                    "checkpoint": item["checkpoint"],
                    "psnr": metric["psnr"],
                    "ssim": metric["ssim"],
                    "lpips": metric["lpips"],
                }
            )
            if i < args.save_visuals:
                pred_images.append(add_caption(tensor_to_bgr_uint8(pred), item["tag"]))

        if i < args.save_visuals:
            tiles = [add_caption(degraded, "degraded"), *pred_images, add_caption(gt, "gt")]
            cv2.imwrite(str(vis_dir / name), cv2.hconcat(tiles))

    df = pd.DataFrame(rows)
    per_image_path = output_dir / "per_image_metrics_long.csv"
    df.to_csv(per_image_path, index=False)
    summary = summarize(df, output_dir / "summary.csv")
    summary_json = summary.to_dict(orient="records")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print("Ablation evaluation complete.")
    print(f"Saved per-image metrics: {per_image_path}")
    print(f"Saved summary: {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()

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
from src.models import UNetGenerator
from src.utils import MetricEvaluator, ensure_dir, tensor_to_bgr_uint8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare traditional filters against restoration model.")
    parser.add_argument("--paired_root", type=str, default="dataset_prepared")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--generator_ckpt", type=str, default="")
    parser.add_argument("--disable_lpips", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs/baseline_compare")
    parser.add_argument("--save_images", type=int, default=80)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images")
    return parser.parse_args()


def to_batch(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.unsqueeze(0).to(device)


def apply_median(img):
    return cv2.medianBlur(img, 3)


def apply_bilateral(img):
    return cv2.bilateralFilter(img, d=9, sigmaColor=60, sigmaSpace=60)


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
    if len(names) == 0:
        raise RuntimeError(f"No paired files found in {degraded_dir} and {gt_dir}")

    metric_eval = MetricEvaluator(device=device, with_lpips=not args.disable_lpips)
    face_prior = FacePriorHeatmap()

    model = None
    if args.generator_ckpt:
        ckpt = torch.load(args.generator_ckpt, map_location=device)
        if "generator" in ckpt:
            state_dict = ckpt["generator"]
            in_channels = int(ckpt.get("in_channels", state_dict["down1.block.0.weight"].shape[1]))
        else:
            state_dict = ckpt
            in_channels = int(state_dict["down1.block.0.weight"].shape[1])
        model = UNetGenerator(in_channels=in_channels, out_channels=3).to(device).eval()
        model.load_state_dict(state_dict)

    rows = []
    summary_store = {
        "degraded": {"psnr": [], "ssim": [], "lpips": []},
        "median": {"psnr": [], "ssim": [], "lpips": []},
        "bilateral": {"psnr": [], "ssim": [], "lpips": []},
    }
    if model is not None:
        summary_store["model"] = {"psnr": [], "ssim": [], "lpips": []}

    for i, name in enumerate(tqdm(names, desc="Baseline evaluate", dynamic_ncols=True)):
        degraded = load_bgr(degraded_dir / name, args.image_size)
        gt = load_bgr(gt_dir / name, args.image_size)

        median = apply_median(degraded)
        bilateral = apply_bilateral(degraded)

        deg_t = bgr_to_tensor(degraded).to(device)
        gt_t = bgr_to_tensor(gt).to(device)
        median_t = bgr_to_tensor(median).to(device)
        bilateral_t = bgr_to_tensor(bilateral).to(device)

        m_deg = metric_eval(to_batch(deg_t, device), to_batch(gt_t, device))
        m_med = metric_eval(to_batch(median_t, device), to_batch(gt_t, device))
        m_bil = metric_eval(to_batch(bilateral_t, device), to_batch(gt_t, device))

        row = {
            "name": name,
            "degraded_psnr": m_deg["psnr"],
            "degraded_ssim": m_deg["ssim"],
            "degraded_lpips": m_deg["lpips"],
            "median_psnr": m_med["psnr"],
            "median_ssim": m_med["ssim"],
            "median_lpips": m_med["lpips"],
            "bilateral_psnr": m_bil["psnr"],
            "bilateral_ssim": m_bil["ssim"],
            "bilateral_lpips": m_bil["lpips"],
        }

        for k, v in m_deg.items():
            summary_store["degraded"][k].append(v)
        for k, v in m_med.items():
            summary_store["median"][k].append(v)
        for k, v in m_bil.items():
            summary_store["bilateral"][k].append(v)

        model_pred = None
        if model is not None:
            with torch.no_grad():
                if in_channels > 3:
                    prior = face_prior(degraded)
                    prior_t = torch.from_numpy(prior).float().to(device)
                    cond = torch.cat([deg_t, prior_t], dim=0).unsqueeze(0)
                else:
                    cond = deg_t.unsqueeze(0)
                model_pred = model(cond)[0]
                m_model = metric_eval(model_pred.unsqueeze(0), gt_t.unsqueeze(0))
            row.update(
                {
                    "model_psnr": m_model["psnr"],
                    "model_ssim": m_model["ssim"],
                    "model_lpips": m_model["lpips"],
                }
            )
            for k, v in m_model.items():
                summary_store["model"][k].append(v)

        rows.append(row)

        if i < args.save_images:
            canvas = [degraded, median, bilateral]
            if model_pred is not None:
                canvas.append(tensor_to_bgr_uint8(model_pred))
            canvas.append(gt)
            cv2.imwrite(str(vis_dir / name), cv2.hconcat(canvas))

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "per_image_metrics.csv", index=False)

    summary = {}
    for method, vals in summary_store.items():
        summary[method] = {
            "psnr": float(torch.tensor(vals["psnr"]).mean().item()) if vals["psnr"] else float("nan"),
            "ssim": float(torch.tensor(vals["ssim"]).mean().item()) if vals["ssim"] else float("nan"),
            "lpips": float(torch.tensor(vals["lpips"]).mean().item()) if vals["lpips"] else float("nan"),
        }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Baseline comparison complete.")
    print(f"Saved summary: {output_dir / 'summary.json'}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.datasets import list_images, split_files
from src.data.degradation import DegradationPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build paired restoration dataset from clean FFHQ images.")
    parser.add_argument("--clean_root", type=str, default="dataset/thumbnails128x128")
    parser.add_argument("--out_root", type=str, default="dataset_prepared")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_images", type=int, default=0, help="0 means no limit.")
    return parser.parse_args()


def stable_seed(base_seed: int, path: Path) -> int:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()
    return (base_seed + int(digest[:8], 16)) % (2**32 - 1)


def load_and_resize(path: Path, image_size: int):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if img.shape[0] != image_size or img.shape[1] != image_size:
        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return img


def main() -> None:
    args = parse_args()
    clean_root = Path(args.clean_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    files = list_images(clean_root)
    if args.max_images > 0:
        files = files[: args.max_images]
    if len(files) == 0:
        raise RuntimeError(f"No images found in {clean_root}")

    split_map = {
        "train": split_files(files, "train", train_ratio=args.train_ratio, val_ratio=args.val_ratio),
        "val": split_files(files, "val", train_ratio=args.train_ratio, val_ratio=args.val_ratio),
        "test": split_files(files, "test", train_ratio=args.train_ratio, val_ratio=args.val_ratio),
    }
    degradation = DegradationPipeline()
    manifest_rows = []

    for split, subset in split_map.items():
        degraded_dir = out_root / split / "degraded"
        gt_dir = out_root / split / "gt"
        degraded_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)

        for idx, src_path in enumerate(tqdm(subset, desc=f"Preparing {split}", dynamic_ncols=True)):
            gt = load_and_resize(src_path, args.image_size)
            if gt is None:
                continue
            rng_seed = stable_seed(args.seed, src_path)
            rng = np.random.default_rng(rng_seed)
            degraded = degradation(gt, rng=rng)

            out_name = f"{idx:06d}_{src_path.stem}.png"
            cv2.imwrite(str(gt_dir / out_name), gt)
            cv2.imwrite(str(degraded_dir / out_name), degraded)
            manifest_rows.append(
                {
                    "split": split,
                    "name": out_name,
                    "source_path": str(src_path),
                    "gt_path": str(gt_dir / out_name),
                    "degraded_path": str(degraded_dir / out_name),
                }
            )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_root / "manifest.csv", index=False)
    print(f"Prepared dataset saved to: {out_root}")
    print(f"Manifest: {out_root / 'manifest.csv'}")


if __name__ == "__main__":
    main()

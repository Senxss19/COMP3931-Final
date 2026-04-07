from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.degradation import DegradationPipeline
from src.data.face_prior import FacePriorHeatmap

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def list_images(root: Path) -> list[Path]:
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def split_files(
    files: list[Path],
    split: Literal["train", "val", "test"],
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
) -> list[Path]:
    n = len(files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    if split == "train":
        return files[:n_train]
    if split == "val":
        return files[n_train : n_train + n_val]
    return files[n_train + n_val :]


def load_bgr(path: Path, image_size: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    if img.shape[0] != image_size or img.shape[1] != image_size:
        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return img


def bgr_to_tensor(image_bgr: np.ndarray, normalize_to_tanh: bool = True) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
    if normalize_to_tanh:
        x = x * 2.0 - 1.0
    return x


class FFHQRestorationDataset(Dataset):
    """
    Dynamic mode:
      Uses clean FFHQ images and synthesizes degradation at read-time.
    Paired mode:
      Uses pre-generated dataset root:
      out_root/{train|val|test}/{degraded|gt}/*.png
    """

    def __init__(
        self,
        clean_root: str | Path,
        split: Literal["train", "val", "test"] = "train",
        image_size: int = 128,
        mode: Literal["dynamic", "paired"] = "dynamic",
        paired_root: str | Path | None = None,
        train_ratio: float = 0.9,
        val_ratio: float = 0.05,
        concat_face_prior: bool = True,
        random_hflip: bool = True,
    ) -> None:
        self.clean_root = Path(clean_root)
        self.split = split
        self.image_size = image_size
        self.mode = mode
        self.paired_root = Path(paired_root) if paired_root else None
        self.concat_face_prior = concat_face_prior
        self.random_hflip = random_hflip and split == "train"
        self.degradation = DegradationPipeline()
        self.face_prior = FacePriorHeatmap()

        if mode == "dynamic":
            all_files = list_images(self.clean_root)
            if len(all_files) == 0:
                raise RuntimeError(f"No image files found under {self.clean_root}")
            self.files = split_files(all_files, split, train_ratio=train_ratio, val_ratio=val_ratio)
            self.names = [f.name for f in self.files]
        else:
            if self.paired_root is None:
                raise ValueError("paired_root is required for paired mode.")
            degraded_dir = self.paired_root / split / "degraded"
            gt_dir = self.paired_root / split / "gt"
            if not degraded_dir.exists() or not gt_dir.exists():
                raise FileNotFoundError(
                    f"Expected paired dirs not found: {degraded_dir} and {gt_dir}"
                )
            candidates = list_images(degraded_dir)
            self.names = [p.name for p in candidates if (gt_dir / p.name).exists()]
            self.names.sort()
            self.files = candidates
            if len(self.names) == 0:
                raise RuntimeError(f"No paired files found in {degraded_dir} and {gt_dir}")

    def __len__(self) -> int:
        return len(self.names)

    def _apply_aug(self, degraded: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.random_hflip and np.random.rand() < 0.5:
            degraded = cv2.flip(degraded, 1)
            gt = cv2.flip(gt, 1)
        return degraded, gt

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        if self.mode == "dynamic":
            gt_bgr = load_bgr(self.files[idx], self.image_size)
            degraded_bgr = self.degradation(gt_bgr)
            name = self.files[idx].name
        else:
            name = self.names[idx]
            degraded_bgr = load_bgr(self.paired_root / self.split / "degraded" / name, self.image_size)
            gt_bgr = load_bgr(self.paired_root / self.split / "gt" / name, self.image_size)

        degraded_bgr, gt_bgr = self._apply_aug(degraded_bgr, gt_bgr)

        prior_map = self.face_prior(degraded_bgr)
        prior_t = torch.from_numpy(prior_map).float()
        degraded_t = bgr_to_tensor(degraded_bgr, normalize_to_tanh=True)
        gt_t = bgr_to_tensor(gt_bgr, normalize_to_tanh=True)

        if self.concat_face_prior:
            model_input = torch.cat([degraded_t, prior_t], dim=0)
        else:
            model_input = degraded_t

        return {
            "input": model_input,
            "degraded": degraded_t,
            "target": gt_t,
            "face_prior": prior_t,
            "name": name,
        }

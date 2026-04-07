from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


class CSVLogger:
    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.rows: list[dict] = []

    def log(self, row: dict) -> None:
        self.rows.append(row)
        df = pd.DataFrame(self.rows)
        df.to_csv(self.csv_path, index=False)

    def to_json(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(self.rows, f, indent=2, ensure_ascii=False)


def plot_training_curves(csv_path: str | Path, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    plt.figure(figsize=(10, 5))
    for key in ["train_g_total", "train_d_loss", "val_l1", "val_perceptual"]:
        if key in df.columns:
            plt.plot(df["epoch"], df[key], label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curves.png", dpi=140)
    plt.close()

    plt.figure(figsize=(10, 5))
    for key in ["val_psnr", "val_ssim", "val_lpips"]:
        if key in df.columns:
            plt.plot(df["epoch"], df[key], label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "metric_curves.png", dpi=140)
    plt.close()

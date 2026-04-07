from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments import select_ablations
from src.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create publication-style ablation visualizations.")
    parser.add_argument("--runs_root", type=str, default="outputs/ablation")
    parser.add_argument("--run_prefix", type=str, default="ablation")
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Subset of tags: full no_face_prior no_perceptual no_gan l1_only",
    )
    parser.add_argument("--eval_summary", type=str, default="outputs/ablation_eval/summary.csv")
    parser.add_argument("--output_dir", type=str, default="outputs/ablation_figures")
    parser.add_argument("--dpi", type=int, default=320)
    return parser.parse_args()


def setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "#FCFCFC",
        }
    )


def save_fig(fig, out_base: Path, dpi: int) -> None:
    fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def best_val_row(df: pd.DataFrame) -> pd.Series:
    if "val_lpips" in df.columns and df["val_lpips"].notna().any():
        idx = df["val_lpips"].idxmin()
    else:
        idx = df["val_psnr"].idxmax()
    return df.loc[idx]


def plot_training_curves(histories: dict[str, pd.DataFrame], labels: dict[str, str], output_dir: Path, dpi: int) -> None:
    metrics = [("val_psnr", "PSNR (dB)"), ("val_ssim", "SSIM"), ("val_lpips", "LPIPS")]
    colors = ["#00429d", "#5681c7", "#76b7b2", "#d08770", "#bc5090", "#ffa600", "#3a3a3a"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.4))
    for ax, (metric, title) in zip(axes, metrics):
        for idx, (run_name, df) in enumerate(histories.items()):
            if metric not in df.columns:
                continue
            ax.plot(
                df["epoch"],
                df[metric],
                label=labels.get(run_name, run_name),
                color=colors[idx % len(colors)],
                linewidth=1.9,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(f"Validation {title}")
        if metric == "val_lpips":
            ax.invert_yaxis()
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=max(2, len(legend_labels)), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, output_dir / "fig_ablation_training_curves", dpi)


def plot_test_summary(summary: pd.DataFrame, ordered_labels: list[str], output_dir: Path, dpi: int) -> None:
    summary = summary.copy()
    summary["model"] = summary["model"].astype(str)
    keep = [m for m in ordered_labels if m in set(summary["model"])]
    if "Degraded Input" in set(summary["model"]):
        keep = ["Degraded Input", *keep]
    if not keep:
        raise RuntimeError("No matching models found in eval summary for plotting.")
    summary = summary.set_index("model").loc[keep].reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.4))
    metric_defs = [
        ("psnr_mean", "psnr_std", "PSNR (dB)", False),
        ("ssim_mean", "ssim_std", "SSIM", False),
        ("lpips_mean", "lpips_std", "LPIPS", True),
    ]
    x = np.arange(len(summary))
    bar_colors = ["#d9d9d9" if m == "Degraded Input" else "#3d7ea6" for m in summary["model"]]

    for ax, (mean_col, std_col, title, invert) in zip(axes, metric_defs):
        vals = summary[mean_col].to_numpy()
        errs = summary[std_col].fillna(0.0).to_numpy()
        ax.bar(x, vals, yerr=errs, color=bar_colors, edgecolor="#303030", linewidth=0.8, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(summary["model"], rotation=24, ha="right")
        ax.set_ylabel(title)
        ax.set_title(f"Test {title}")
        if invert:
            ax.invert_yaxis()
        ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    fig.tight_layout()
    save_fig(fig, output_dir / "fig_ablation_test_summary", dpi)


def plot_improvement_heatmap(summary: pd.DataFrame, ref_label: str, ordered_labels: list[str], output_dir: Path, dpi: int) -> None:
    if ref_label not in set(summary["model"]):
        return

    summary = summary.set_index("model")
    labels = [m for m in ordered_labels if m in summary.index]
    ref = summary.loc[ref_label]

    matrix = []
    for m in labels:
        row = summary.loc[m]
        matrix.append(
            [
                row["psnr_mean"] - ref["psnr_mean"],
                row["ssim_mean"] - ref["ssim_mean"],
                ref["lpips_mean"] - row["lpips_mean"],
            ]
        )
    data = np.array(matrix, dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    vmax = max(1e-6, float(np.nanmax(np.abs(data))))
    im = ax.imshow(data, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Delta PSNR", "Delta SSIM", "LPIPS Gain"])
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title(f"Relative to {ref_label}")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:+.4f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Improvement Scale")
    fig.tight_layout()
    save_fig(fig, output_dir / "fig_ablation_relative_heatmap", dpi)


def main() -> None:
    args = parse_args()
    setup_style()

    output_dir = ensure_dir(args.output_dir)
    runs_root = Path(args.runs_root)
    selected = select_ablations(args.experiments)

    histories = {}
    labels = {}
    val_rows = []
    ordered_model_names = []

    for cfg in selected:
        run_name = f"{args.run_prefix}_{cfg.tag}"
        log_path = runs_root / run_name / "logs" / "train_log.csv"
        if not log_path.exists():
            raise FileNotFoundError(f"Missing train log: {log_path}")
        df = pd.read_csv(log_path)
        if df.empty:
            continue

        histories[run_name] = df
        labels[run_name] = cfg.name
        ordered_model_names.append(cfg.name)

        best_row = best_val_row(df)
        val_rows.append(
            {
                "model": cfg.name,
                "run_name": run_name,
                "best_epoch": int(best_row["epoch"]),
                "val_psnr": float(best_row.get("val_psnr", np.nan)),
                "val_ssim": float(best_row.get("val_ssim", np.nan)),
                "val_lpips": float(best_row.get("val_lpips", np.nan)),
                "train_g_total": float(best_row.get("train_g_total", np.nan)),
                "train_d_loss": float(best_row.get("train_d_loss", np.nan)),
            }
        )

    if not histories:
        raise RuntimeError("No valid ablation logs were loaded.")

    plot_training_curves(histories, labels, output_dir, args.dpi)

    test_summary_path = Path(args.eval_summary)
    if not test_summary_path.exists():
        raise FileNotFoundError(f"Missing eval summary: {test_summary_path}")
    test_summary = pd.read_csv(test_summary_path)
    plot_test_summary(test_summary, ordered_model_names, output_dir, args.dpi)

    full_label = next((cfg.name for cfg in selected if cfg.tag == "full"), ordered_model_names[0])
    plot_improvement_heatmap(test_summary, full_label, ordered_model_names, output_dir, args.dpi)

    val_df = pd.DataFrame(val_rows)
    merged = val_df.merge(test_summary, on="model", how="left")
    merged.to_csv(output_dir / "ablation_report_table.csv", index=False)
    print("Ablation visualization complete.")
    print(f"Saved figures and table to: {output_dir}")


if __name__ == "__main__":
    main()

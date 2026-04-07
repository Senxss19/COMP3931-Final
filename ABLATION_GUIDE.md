# Portrait Restoration Ablation Guide

## 1) Run all ablation trainings

```bash
python ablation_train.py --execute
```

Default experiments:

1. `ablation_full`: Face prior + GAN + perceptual + L1
2. `ablation_no_face_prior`: remove face prior channels
3. `ablation_no_perceptual`: perceptual loss weight = 0
4. `ablation_no_gan`: adversarial loss weight = 0
5. `ablation_l1_only`: only L1 loss

## 2) Evaluate all ablation checkpoints on paired test set

```bash
python ablation_eval.py \
  --paired_root dataset_prepared \
  --split test \
  --runs_root outputs/ablation \
  --run_prefix ablation \
  --output_dir outputs/ablation_eval
```

Main outputs:

- `outputs/ablation_eval/per_image_metrics_long.csv`
- `outputs/ablation_eval/summary.csv`
- `outputs/ablation_eval/summary.json`
- `outputs/ablation_eval/visuals/*.png`

## 3) Create publication-style figures

```bash
python ablation_visualize.py \
  --runs_root outputs/ablation \
  --run_prefix ablation \
  --eval_summary outputs/ablation_eval/summary.csv \
  --output_dir outputs/ablation_figures
```

Main outputs:

- `fig_ablation_training_curves.(png/pdf)`
- `fig_ablation_test_summary.(png/pdf)`
- `fig_ablation_relative_heatmap.(png/pdf)`
- `ablation_report_table.csv`

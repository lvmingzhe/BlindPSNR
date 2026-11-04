# BlindPSNR

Official implementation of **"BlindPSNR: A No-Reference Fidelity Predictor for Low-Light Image Enhancement"** (IEEE Signal Processing Letters, 2026).

## Overview

Low-light image enhancement methods expose tunable parameters whose optimal settings vary per scene. BlindPSNR is a paired-input fidelity predictor that takes both the low-light image and the enhanced candidate to predict PSNR without ground-truth references, enabling automatic candidate selection at deployment time.

**Key results on the held-out test set** (57 candidate groups, 13,281 candidates):

| Method | Input | SRCC | Top-1 | Top-5 | Regret (dB) |
|--------|-------|------|-------|-------|-------------|
| MUSIQ (best NR-IQA) | E only | 0.44 | 0% | 0% | 5.9 |
| Scalar regression | E only | 0.923 | 54.4% | 71.9% | 1.62 |
| Early concatenation | (L, E) | 0.964 | 94.7% | 100% | 0.05 |
| **BlindPSNR (ours)** | **(L, E)** | **0.960** | **89.5%** | **100%** | **0.026** |

## Architecture

<p align="center">
  <img src="images/framework.png" width="95%">
</p>
<p align="center"><b>Overview of BlindPSNR.</b> <i>Top</i> (blue, dashed, training only): an analytic full-reference module computes the global log-MSE target <i>s</i> from enhanced / ground-truth pairs. <i>Bottom</i> (green, solid, deployed): the no-reference scoring network processes the enhanced candidate <i>E</i> and the low-light input <i>L</i> through a shared ConvNeXt backbone, windowed cross-attention and an FPN decoder; the predicted PSNR is derived from the global score head. The two parts are linked during training by <i>L</i><sub>reg</sub> + <i>L</i><sub>gdist</sub>; at inference only the bottom network is needed.</p>

- **Analytic teacher** (training only): the global log-MSE fidelity target is computed analytically from paired (enhanced, ground-truth) data; no learnable teacher network
- **NR student** (deployed): shared ConvNeXt-Tiny backbone over the enhanced candidate and the low-light input, windowed cross-attention fusion, FPN decoder, and a global score head from which the predicted PSNR is derived
- **Training objective**: two terms, `L = L_reg + 0.5 * L_gdist` (heteroscedastic PSNR regression plus global-distribution supervision)
- **Fusion alternatives**: the codebase also supports `early_concat`, `feat_diff`, `feat_concat`, and `siamese_pool` fusion modes via `--fusion_mode` for ablation studies

## Installation

```bash
pip install -r requirements.txt
```

## Data Preparation

Source images must be obtained from their original authors:

| Dataset | Source | Layout |
|---------|--------|--------|
| [RealX3D](https://arxiv.org/abs/2512.23437) | Liu et al. | `{scene}/train/` (low), `{scene}/val/` (GT) |
| [LOL-v1/v2](https://daooshee.github.io/BMVC2018website/) | Wei et al. / Yang et al. | `low/`, `high/` |
| [LSRW](https://github.com/JianghaiSCU/R2RNet) | Hai et al. | `low/`, `high/` |
| [mip-NeRF-360](https://jonbarron.info/mipnerf360/) | Barron et al. | Multi-view renders |

### Generate Enhancement Candidates

Classical methods (CLAHE, MSR, Gamma+Denoise):

```bash
python scripts/generate_classical_methods.py \
    --data_root /path/to/RealX3D/lowlight \
    --scenes Chocolate Cupcake GearWorks Laboratory MilkCookie Popcorn Sculpture Ujikintoki \
    --low_subdir train --gt_subdir val \
    --output_dir data/generated/realx3d \
    --output data/splits/manifest_classical_realx3d.json \
    --methods clahe msr gamma_denoise
```

CIDNet variants (requires [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) weights):

```bash
python scripts/generate_cidnet.py \
    --data_root /path/to/RealX3D/lowlight \
    --scenes Chocolate Cupcake GearWorks Laboratory MilkCookie Popcorn Sculpture Ujikintoki \
    --cidnet_root baselines/HVI-CIDNet \
    --output_dir data/generated/realx3d \
    --output data/splits/manifest_cidnet_realx3d.json
```

### Pre-computed Splits

The `data/splits/` directory contains the exact train/val/test manifests used in the paper:

| File | Description | Entries |
|------|-------------|---------|
| `train.json` | Training set (4 data families, 5 enhancement methods) | 145,788 |
| `val.json` | Validation set (stratified 5% sample) | 2,799 |
| `test_heldout.json` | Held-out test (RealX3D, 57 groups) | 13,281 |
| `test_bluehawaii.json` | Blue Hawaii cross-domain test | ~3,400 |
| `lol_test.json` | LOL-v1 test | ~500 |
| `lolv2_real_test.json` | LOL-v2 Real test (split-unseen) | ~3,400 |
| `lolv2_syn_test.json` | LOL-v2 Synthetic test | ~3,500 |
| `test_lsrw.json` | LSRW (domain-unseen) | ~1,750 |
| `test_mip360.json` | mip-NeRF-360 (scene-unseen) | ~1,440 |

Each manifest entry contains image paths and precomputed log-MSE/PSNR targets. **You must update the paths** in the manifest to match your local directory structure (the paths reference the original dataset locations).

## Pretrained Model

Download the pretrained checkpoint from [Releases](https://github.com/lvmingzhe/BlindPSNR/releases) and place it in `checkpoints/`:

```
checkpoints/best_student.pth
```

This checkpoint is the paper model (seed 42, 30 epochs). Its complete training configuration is snapshotted in `configs/paper_full_seed42.json`.

## Quick Start

### Predict PSNR for Enhancement Candidates

```bash
python scripts/predict.py \
    --low_image path/to/low_light.jpg \
    --candidates path/to/candidate1.jpg path/to/candidate2.jpg path/to/candidate3.jpg \
    --model_ckpt checkpoints/best_student.pth
```

### Evaluate on a Test Set

```bash
python scripts/evaluate.py \
    --manifest data/splits/test_heldout.json \
    --model_ckpt checkpoints/best_student.pth \
    --output_dir results/eval
```

### Train from Scratch

```bash
python scripts/train_student.py \
    --train_manifest data/splits/train.json \
    --val_manifest data/splits/val.json \
    --output_dir checkpoints/student \
    --epochs 30
```

### Train with Alternative Fusion Mode

```bash
python scripts/train_student.py \
    --train_manifest data/splits/train.json \
    --val_manifest data/splits/val.json \
    --output_dir checkpoints/early_concat \
    --fusion_mode early_concat \
    --epochs 30
```

Supported fusion modes: `cross_attn` (default, paper model), `early_concat`, `feat_diff`, `feat_concat`, `siamese_pool`, `single`.

### Evaluate NR-IQA Baselines

```bash
python scripts/eval_baselines.py \
    --manifest data/splits/test_heldout.json \
    --output_dir results/baselines

# re-analyze saved scores without recomputing them
python scripts/eval_baselines.py \
    --scores results/baselines/baseline_scores.json \
    --output_dir results/baselines
```

The score direction of each metric follows pyiqa's `lower_better` attribute (NIQE, BRISQUE and PIQE: lower is better); scores are oriented so that higher is better before computing PLCC/SRCC and selecting candidates. `baseline_scores.json` keeps the raw pyiqa scores.

## Data Format

The data manifest is a JSON list where each entry describes a triplet:

```json
[
    {
        "scene": "Chocolate",
        "image": "1.JPG",
        "low_path": "path/to/low_light/1.JPG",
        "gt_path": "path/to/ground_truth/1.JPG",
        "enhanced_path": "path/to/enhanced/1.JPG",
        "method": "cidnet_gen",
        "psnr": 20.5,
        "log_mse": -4.72
    }
]
```

- **Training** requires `low_path`, `gt_path`, `enhanced_path`, `psnr`, and `log_mse`
- **Inference** (`predict.py`) only requires the low-light image and enhanced candidates

## Project Structure

```
BlindPSNR/
├── src/
│   ├── model.py              # DLESModel with windowed cross-attention (+ fusion alternatives)
│   ├── losses.py             # Training objective (L_reg + L_gdist)
│   ├── dataset.py            # Dataset and scene-group sampler
│   └── analytic_teacher.py   # Exact FR teacher (no learnable parameters)
├── scripts/
│   ├── predict.py            # Inference on individual images
│   ├── evaluate.py           # Evaluation with PLCC/SRCC/Top-k/Regret
│   ├── train_student.py      # Training script (supports multiple fusion modes)
│   ├── eval_baselines.py     # NR-IQA baseline evaluation
│   ├── generate_classical_methods.py  # CLAHE / MSR / Gamma+Denoise generation
│   └── generate_cidnet.py    # CIDNet parameter-sweep generation
├── data/
│   └── splits/               # Train/val/test manifests (JSON)
├── configs/
│   └── paper_full_seed42.json  # Exact config of the paper model
├── checkpoints/              # Model weights
├── requirements.txt
└── LICENSE
```

## Training Configuration Notes

The paper model uses `recompute_train_targets=false` (see `configs/paper_full_seed42.json`). This means:
- **L_reg** uses the full-image precomputed log-MSE from the manifest (stable target)
- **L_gdist** uses crop-level log-MSE computed on the fly by the analytic teacher (fine-grained target)

This multi-scale supervision design provides complementary global and local signals. See the paper's supplementary material for the ablation.

## Citation

```bibtex
@article{lyu2026blindpsnr,
  title   = {{BlindPSNR}: A No-Reference Fidelity Predictor for Low-Light Image Enhancement},
  author  = {Lyu, Mingzhe and Cui, Jinqiang and Zhang, Hong},
  journal = {IEEE Signal Processing Letters},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

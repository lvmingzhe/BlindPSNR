# BlindPSNR

Official implementation of **"BlindPSNR: A No-Reference Fidelity Predictor for Low-Light Image Enhancement"** (under review at IEEE Signal Processing Letters, 2026).

## Overview

Low-light image enhancement methods expose tunable parameters whose optimal settings vary per scene. BlindPSNR is a no-reference network that predicts PSNR without ground-truth references, enabling automatic candidate selection at deployment time.

**Key results on the held-out test set** (57 candidate groups). All seven NR-IQA baselines (NIQE, BRISQUE, PIQE, MUSIQ, MANIQA, HyperIQA, TOPIQ) achieve 0% top-1 selection accuracy:

| Method | SRCC | Top-1 | Top-5 | Regret (dB) |
|--------|------|-------|-------|-------------|
| MUSIQ (best NR-IQA baseline) | 0.44 | 0% | 0% | 5.9 |
| Scalar regression | 0.923 | 54.4% | 71.9% | 1.62 |
| **BlindPSNR (ours)** | **0.960** | **89.5%** | **100%** | **0.026** |

## Architecture

<p align="center">
  <img src="images/framework.png" width="95%">
</p>
<p align="center"><b>Overview of BlindPSNR.</b> <i>Top</i> (blue, dashed, training only): an analytic full-reference module computes the global log-MSE target <i>s</i> from enhanced / ground-truth pairs. <i>Bottom</i> (green, solid, deployed): the no-reference scoring network processes the enhanced candidate <i>E</i> and the low-light input <i>L</i> through a shared ConvNeXt backbone, windowed cross-attention and an FPN decoder; the predicted PSNR is derived from the global score head. The two parts are linked during training by <i>L</i><sub>reg</sub> + <i>L</i><sub>gdist</sub>; at inference only the bottom network is needed.</p>

- **Analytic teacher** (training only): the global log-MSE fidelity target is computed analytically from paired (enhanced, ground-truth) data; no learnable teacher network
- **NR student** (deployed): shared ConvNeXt-Tiny backbone over the enhanced candidate and the low-light input, windowed cross-attention fusion, FPN decoder, and a global score head from which the predicted PSNR is derived
- **Training objective**: two terms, `L = L_reg + 0.5 * L_gdist` (heteroscedastic PSNR regression plus global-distribution supervision)

## Installation

```bash
pip install -r requirements.txt
```

## Pretrained Model

Download the pretrained checkpoint from [Releases](https://github.com/lvmingzhe/BlindPSNR/releases) and place it in `checkpoints/`:

```
checkpoints/best_student.pth
```

This checkpoint is the paper's full model (seed 42). Its complete training configuration is snapshotted in `configs/paper_full_seed42.json`.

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
    --manifest data/test.json \
    --model_ckpt checkpoints/best_student.pth \
    --output_dir results/eval
```

### Evaluate NR-IQA Baselines

```bash
python scripts/eval_baselines.py \
    --manifest data/test.json \
    --output_dir results/baselines
```

### Train from Scratch

```bash
python scripts/train_student.py \
    --train_manifest data/train.json \
    --val_manifest data/val.json \
    --output_dir checkpoints/student \
    --epochs 30
```

The exact hyperparameters used for the paper's full model are recorded in `configs/paper_full_seed42.json` (ConvNeXt-Tiny, AdamW, cosine LR 3e-4 with 3-epoch warmup, batch 16, 384x384 crops, 30 epochs, seed 42).

## Data Format

The data manifest is a JSON list where each entry describes a triplet:

```json
[
    {
        "scene": "bike",
        "image": "1.JPG",
        "low_path": "/path/to/low_light/1.JPG",
        "gt_path": "/path/to/ground_truth/1.JPG",
        "enhanced_path": "/path/to/enhanced/1.JPG",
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
│   ├── model.py              # DLESModel with windowed cross-attention
│   ├── losses.py             # Training objective (L_reg + L_gdist)
│   ├── dataset.py            # Dataset and scene-group sampler
│   └── analytic_teacher.py   # Exact FR teacher (no learnable parameters)
├── scripts/
│   ├── predict.py            # Inference on individual images
│   ├── evaluate.py           # Evaluation with PLCC/SRCC/Top-k/Regret
│   ├── train_student.py      # Training script
│   └── eval_baselines.py     # NR-IQA baseline evaluation
├── configs/
│   └── paper_full_seed42.json  # Exact config of the paper's full model
├── checkpoints/              # Model weights
├── requirements.txt
└── LICENSE
```

## Citation

```bibtex
@article{lyu2026blindpsnr,
  title   = {{BlindPSNR}: A No-Reference Fidelity Predictor for Low-Light Image Enhancement},
  author  = {Lyu, Mingzhe and Cui, Jinqiang and Zhang, Hong},
  journal = {IEEE Signal Processing Letters (under review)},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

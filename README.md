# BlindPSNR

Official implementation of **"BlindPSNR: A No-Reference Fidelity Predictor for Low-Light Enhancement Candidate Selection"** (IEEE Signal Processing Letters, 2026).

## Overview

Low-light image enhancement methods expose tunable parameters whose optimal settings vary per scene. BlindPSNR is a no-reference network that predicts PSNR without ground-truth references, enabling automatic candidate selection at deployment time.

**Key results on held-out test set:**

| Method | SRCC | Top-1 | Regret (dB) |
|--------|------|-------|-------------|
| MUSIQ (best baseline) | 0.436 | 0.0% | 5.88 |
| **BlindPSNR (ours)** | **0.900** | **87.7%** | **0.034** |

## Architecture

- **Analytic teacher**: Dense log-MSE error maps computed from paired (enhanced, GT) data
- **NR student**: Dual-input ConvNeXt-Tiny with windowed cross-attention fusing the enhanced candidate and low-light input
- **Training objective**: Seven-term loss (heteroscedastic regression + global/dense error supervision + consistency + pairwise ranking + top-k contrastive)

## Installation

```bash
pip install -r requirements.txt
```

## Pretrained Model

Download the pretrained checkpoint from [Releases](https://github.com/lvmingzhe/BlindPSNR/releases) and place it in `checkpoints/`:

```
checkpoints/best_student.pth
```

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
│   ├── losses.py             # Seven-term training objective
│   ├── dataset.py            # Dataset and scene-group sampler
│   └── analytic_teacher.py   # Exact FR teacher (no learnable parameters)
├── scripts/
│   ├── predict.py            # Inference on individual images
│   ├── evaluate.py           # Evaluation with PLCC/SRCC/Top-k/Regret
│   ├── train_student.py      # Training script
│   └── eval_baselines.py     # NR-IQA baseline evaluation
├── checkpoints/              # Model weights
├── requirements.txt
└── LICENSE
```

## Citation

```bibtex
@article{lyu2026blindpsnr,
  title   = {{BlindPSNR}: A No-Reference Fidelity Predictor for Low-Light Enhancement Candidate Selection},
  author  = {Lyu, Mingzhe and Cui, Jinqiang and Zhang, Hong},
  journal = {IEEE Signal Processing Letters},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

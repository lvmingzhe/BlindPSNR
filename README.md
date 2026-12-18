# BlindPSNR

Official implementation of **"BlindPSNR: A Brightness-Conditioned No-Reference Fidelity Predictor for Low-Light Image Enhancement"** (*IEEE Signal Processing Letters*, 2026).

## Overview

Low-light image enhancement (LLIE) methods expose tunable parameters whose optimal settings vary per scene, yet ground-truth normal-exposure references are unavailable at deployment time. Because MSE between an enhanced candidate $\mathbf{E}$ and its normal-exposure reference $\mathbf{G}$ decomposes exactly into a brightness term $B = \frac{1}{3}\|\boldsymbol{\mu}_E - \boldsymbol{\mu}_G\|^2$ and a mean-aligned content term $R = \text{MSE}(\mathbf{E} - \boldsymbol{\mu}_E, \mathbf{G} - \boldsymbol{\mu}_G)$, where $\boldsymbol{\mu}_G$ is unobservable from $(\mathbf{L}, \mathbf{E})$ across varying-exposure scenes, **BlindPSNR** decouples the two terms:

$$\hat{p}(\mathbf{t}) = -10\log_{10}\big(B(\boldsymbol{\mu}_E, \mathbf{t}) + \hat{R}(\mathbf{L}, \mathbf{E})\big)$$

- **$B(\boldsymbol{\mu}_E, \mathbf{t})$** is computed analytically against a user- or pipeline-supplied target brightness $\mathbf{t}$ (no learning required).
- **$\hat{R}(\mathbf{L}, \mathbf{E}) = \exp(s_\mathcal{S})$** is predicted by a no-reference neural network $\mathcal{S}$ using the low-light image $\mathbf{L}$ as structural context.

### Main Results Across 6 Datasets / 18 Disjoint Test Pools

Evaluated over **18 disjoint LLIE test pools** (6 datasets, 674 images, 147,202 candidates; 3 training seeds: `42, 123, 456`, evaluated at the last epoch):

| Target Mode | Method | Selection Regret (dB ↓) | Top-1@0.1 dB (% ↑) | PSNR MAE (dB ↓) | Mean Bias (dB) | PLCC (↑) |
|-------------|--------|-------------------------|--------------------|-----------------|----------------|----------|
| No target | Unconditioned (`ours w/o B(t)`) | 3.36 | 19.5 | 2.79 | -0.20 | 0.68 |
| Coarse (±16/255) | Brightness-only (`ours w/o R_hat`) | 1.90 | 20.1 | 3.58 | — | — |
| Coarse (±16/255) | **BlindPSNR (ours)** | **1.00** | **32.7** | **1.28** | — | — |
| Medium (±8/255) | Brightness-only (`ours w/o R_hat`) | 1.28 | 31.0 | 3.36 | — | — |
| Medium (±8/255) | **BlindPSNR (ours)** | **0.56** | **42.2** | **0.98** | — | — |
| Exact (`t = mu_G`) | Brightness-only (`ours w/o R_hat`) | 0.77 | 52.6 | 2.63 | — | — |
| Exact (`t = mu_G`) | **BlindPSNR (ours)** | **0.29** | **59.0** | **0.75** | **+0.23** | **0.971** |
| Deployment (`t = 0.5`, no GT) | Brightness-only / Unconditioned / **BlindPSNR** | 1.91 / 2.03 / **0.33** | — | — | — | — |

On four completely unseen enhancement methods (Zero-DCE, Zero-DCE++, ChebyLighter, DarkIR), BlindPSNR achieves **0.73 dB** exact-target MAE across the 18 pools (comparable to **0.75 dB** on seen methods).

## Architecture & Training Objective

<p align="center">
  <img src="images/framework.png" width="95%">
</p>
<p align="center"><b>Overview of BlindPSNR (v2.0).</b> <i>Top</i> (training): analytic mean-aligned log-MSE target <i>s</i> = ln max(<i>R</i>, 10<sup>-6</sup>) supervises the no-reference network via <i>L</i><sub>reg</sub> + 0.5 <i>L</i><sub>gdist</sub> + 0.25 <i>L</i><sub>rank</sub>. <i>Bottom</i> (deployed): a shared ConvNeXt-Tiny backbone processes recentered <i>E</i> and unchanged <i>L</i> in two 3-channel forward passes, followed by windowed cross-attention, FPN, and GAP to predict <i>s</i><sub>S</sub>, combined analytically with <i>B</i>(&mu;<sub>E</sub>, <i>t</i>).</p>

- **Pre-backbone normalization**: the enhanced candidate is channel-mean recentered before the backbone ($\mathbf{E} \leftarrow \mathbf{E} - \boldsymbol{\mu}_E + 0.45$), leaving $\mathbf{L}$ unchanged.
- **Two 3-channel forward passes**: a shared ConvNeXt-Tiny backbone extracts multi-scale features at strides 8/16/32 (no 6-channel input concatenation), fused by windowed cross-attention (windows 8/4/2, 64×64-pixel regions), an FPN decoder (128 channels), and global average pooling on finest and coarsest maps (256-d, 34.9 M parameters).
- **Analytic targets & 3-term loss** (`configs/blindpsnr_r1.json`, `recompute_train_targets=false`, 8-pixel border excluded, $\epsilon = 10^{-6}$):
  - $\mathcal{L}_{\text{reg}}$ (weight `1.0`): heteroscedastic regression against the precomputed full-image log content error $\bar{s} = \ln\max(R, \epsilon)$.
  - $\mathcal{L}_{\text{gdist}}$ (weight `0.5`): smooth-$\ell_1$ generalized distillation against the crop-level target $s_c$ recomputed on the $384\times 384$ training crop (with crop channel means removed).
  - $\mathcal{L}_{\text{rank}}$ (weight `0.25`): pairwise logistic ordering + smooth-$\ell_1$ gap regression ($\beta = 0.25$) on content PSNR $q = -(10/\ln 10)\bar{s}$.
- **No validation early stopping**: trained with AdamW (`lr=3e-4`, `weight_decay=0.05`, 3-epoch warmup + cosine decay, 30 epochs) and evaluated at the last epoch across 3 seeds (`42, 123, 456`).

## Installation

```bash
pip install -r requirements.txt
```

## Pretrained Models

Download the revised **v2.0** 3-seed checkpoints from [Releases (`v2.0`)](https://github.com/lvmingzhe/BlindPSNR/releases/tag/v2.0) and place them in `checkpoints/`:

```
checkpoints/blindpsnr_r1_seed42.pth
checkpoints/blindpsnr_r1_seed123.pth
checkpoints/blindpsnr_r1_seed456.pth
```

The initial-submission unconditioned checkpoints (`v1.0`) remain archived under [Releases (`v1.0`)](https://github.com/lvmingzhe/BlindPSNR/releases/tag/v1.0).

## Quick Start

### 1. Predict Fidelity for Enhancement Candidates (Deployment)

`scripts/predict.py` automatically detects v2.0 brightness-conditioned and v1.0 unconditioned checkpoints:

```bash
# Scalar deployment default target (t = 0.5, no reference image needed)
python scripts/predict.py \
    --low_image path/to/low_light.jpg \
    --candidates path/to/cand1.jpg path/to/cand2.jpg path/to/cand3.jpg \
    --model_ckpt checkpoints/blindpsnr_r1_seed42.pth \
    --target 0.5

# Optional RGB target brightness
python scripts/predict.py \
    --low_image path/to/low_light.jpg \
    --candidates path/to/cand1.jpg path/to/cand2.jpg \
    --model_ckpt checkpoints/blindpsnr_r1_seed42.pth \
    --target 0.45 0.44 0.42
```

### 2. Evaluate on One or All 18 Benchmark Pools

```bash
# Single pool (coarse, medium, exact, and deployment t=0.5)
python scripts/evaluate_conditional.py \
    --manifest data/splits_r1/eval_pools/RealX3D_MilkCookie.json.gz \
    --stats data/splits_r1/eval_stats/RealX3D_MilkCookie.npz \
    --dataset_root /path/to/datasets \
    --model_ckpt checkpoints/blindpsnr_r1_seed42.pth \
    --output_dir results/eval_milkcookie

# Full 18-pool benchmark (6 datasets, 674 images, 147,202 candidates)
python scripts/evaluate_conditional.py \
    --pools_index data/splits_r1/pools_index.json \
    --dataset_root /path/to/datasets \
    --model_ckpt checkpoints/blindpsnr_r1_seed42.pth \
    --output_dir results/eval_18pools_s42
```

### 3. Train from Scratch (v2.0 Recipe)

```bash
python scripts/train_conditional.py \
    --config configs/blindpsnr_r1.json \
    --dataset_root /path/to/datasets \
    --seed 42 \
    --output_dir checkpoints/blindpsnr_r1_s42
```

### 4. Evaluate NR-IQA Baselines

```bash
python scripts/eval_baselines.py \
    --manifest data/splits/test_heldout.json \
    --output_dir results/baselines

# Re-analyze saved scores without recomputing them
python scripts/eval_baselines.py \
    --scores results/baselines/baseline_scores.json \
    --output_dir results/baselines
```

Score directions follow `pyiqa`'s `lower_better` attribute (NIQE, BRISQUE, PIQE: lower is better) and are oriented so that higher = better before correlation and selection. Supplementary Table S-II additionally reports three 2025–2026 NR-IQA methods (A-FINE, MA-CLIP, FGResQ) using their official implementations.

## Datasets, Splits & Precomputed Targets

Source images must be obtained from their original authors:

| Dataset | Source | Role in Revised Benchmark |
|---------|--------|---------------------------|
| [RealX3D](https://doi.org/10.1007/s11263-026-02963-4) | Liu et al. (IJCV 2026) | 5 training scenes (153 pairs) + 4 scene-unseen test pools (114 images) |
| [LOM (Aleth-NeRF)](https://doi.org/10.1609/aaai.v38i2.27908) | Cui et al. (AAAI 2024) | 4 training scenes (156 pairs) + 1 scene-unseen test pool (`buu`, 25 images) |
| [LOL-v1 / LOL-v2](https://daooshee.github.io/BMVC2018website/) | Wei et al. (BMVC 2018) / Yang et al. (TIP 2021) | Training splits (485 + 689 + 900 pairs) + LOL-v2-synthetic test pool (100 images) |
| [LLNeRF](https://doi.org/10.1109/ICCV51070.2023.01161) | Wang et al. (ICCV 2023) | 3 dataset-unseen test pools (`still2/3/4`, 65 images) |
| [LLRS (LL-Gaussian)](https://doi.org/10.1145/3746027.3755375) | Sun et al. (ACM MM 2025) | 6 dataset-unseen test pools (`chair/path/pole/stone/apartment/building`, 200 images) |
| [LSRW (R2RNet)](https://github.com/JianghaiSCU/R2RNet) | Hai et al. (JVCIR 2023) | 3 dataset-unseen test pools (`test/Huawei/Nikon`, 170 images) |

### Revised Manifests & Precomputed Targets (`data/splits_r1/`)

- `data/splits_r1/train_r1.json.gz` & `train_r1_stats.npz`: **2,383** training pairs / **175,550** candidates across 9 LLIE method families (zero pixel-hash overlap with any evaluation pool; non-LLIE `mip-NeRF-360` removed).
- `data/splits_r1/eval_pools/*.json.gz` & `eval_stats/*.npz` (indexed by `pools_index.json`): all **18 evaluation pools** (**674** images, **147,202** candidates), with exact precomputed native-resolution $(\boldsymbol{\mu}_E, \boldsymbol{\mu}_G, B, R, \text{PSNR})$ targets.
- All dataset paths use the `{DATASET_ROOT}` placeholder; pass `--dataset_root /path/to/datasets` to the training/evaluation scripts.

### Candidate-Generation Scripts & Initial-Submission Splits (`data/splits/`)

The candidate-generation scripts (`scripts/generate_classical_methods.py`, `scripts/generate_cidnet.py`) and the 9 original submission manifests (`data/splits/*.json`) are retained for full traceability of the initial submission (`v1.0`, `configs/paper_full_seed42.json`, `scripts/train_student.py`, `scripts/evaluate.py`).

## Project Structure

```
BlindPSNR/
├── src/
│   ├── brightness.py         # Exact B/R decomposition, crop_log_r, target modes (v2.0)
│   ├── model.py              # DLESModel + InputNorm + build_blindpsnr (v2.0 & v1.0)
│   ├── losses.py             # L_reg + L_gdist + L_rank training objective
│   ├── dataset.py            # NRPSNRDataset, ContentErrorDataset, SceneGroupSampler
│   └── analytic_teacher.py   # Analytic FR target helper (eps=1e-6, 8-px border)
├── scripts/
│   ├── predict.py            # Candidate selection (auto-detects v2.0 / v1.0 checkpoints)
│   ├── train_conditional.py  # v2.0 brightness-conditioned 30-epoch trainer
│   ├── evaluate_conditional.py # v2.0 single-pool & 18-pool evaluator (Table II)
│   ├── eval_baselines.py     # pyiqa NR-IQA baseline evaluation
│   ├── generate_classical_methods.py # CLAHE / MSR / Gamma+Denoise candidate generator
│   ├── generate_cidnet.py    # HVI-CIDNet parameter-sweep candidate generator
│   ├── train_student.py      # v1.0 unconditioned trainer & shared pair generators
│   └── evaluate.py           # v1.0 unconditioned evaluator
├── configs/
│   ├── blindpsnr_r1.json     # Exact v2.0 revised model configuration
│   └── paper_full_seed42.json # Archived v1.0 initial-submission configuration
├── data/
│   ├── splits_r1/            # v2.0 training + 18-pool manifests & precomputed targets
│   └── splits/               # Archived v1.0 9 split manifests
├── checkpoints/              # Pretrained weights (download from Releases)
├── images/framework.png      # Revised framework diagram (Fig. 1)
├── requirements.txt
└── LICENSE
```

## Citation

```bibtex
@article{lyu2026blindpsnr,
  title   = {{BlindPSNR}: A Brightness-Conditioned No-Reference Fidelity Predictor for Low-Light Image Enhancement},
  author  = {Lyu, Mingzhe and Cui, Jinqiang and Zhang, Hong},
  journal = {IEEE Signal Processing Letters},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

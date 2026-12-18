"""Brightness/content MSE decomposition and brightness-conditioned PSNR helpers.

Implements Eqs. (1)-(2) and the testing/deployment target rules of:
  "BlindPSNR: A Brightness-Conditioned No-Reference Fidelity Predictor
   for Low-Light Image Enhancement" (IEEE Signal Processing Letters, 2026).

For N-pixel sRGB images E, G in [0, 1]^{N x 3} with channel means mu_E, mu_G:
    MSE(E, G) = B + R
    B = (1/3) ||mu_E - mu_G||^2
    R = MSE(E - mu_E, G - mu_G)
    PSNR(E, G) = -10 log10(B + R)
    p_hat(t)   = -10 log10(B(mu_E, t) + R_hat(L, E))
"""

import gzip
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EPS = 1e-6
BORDER = 8
COARSE_DELTA = 32   # +-16/255 uniform brightness intervals
MEDIUM_DELTA = 16   # +-8/255 uniform brightness intervals


def load_manifest(path):
    """Load a JSON or gzip-compressed JSON (.json.gz) manifest."""
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return json.load(f)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_manifest(data, path):
    """Save a manifest as JSON or gzip-compressed JSON (.json.gz)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.gz':
        with gzip.open(path, 'wt', encoding='utf-8', compresslevel=9) as f:
            json.dump(data, f, separators=(',', ':'))
    else:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)


def compute_image_means(image_path, border=BORDER):
    """Compute per-channel mean RGB in [0, 1] with the standard 8-pixel border crop."""
    arr = np.asarray(Image.open(image_path).convert('RGB'), dtype=np.float64)
    if border > 0 and arr.shape[0] > 2 * border and arr.shape[1] > 2 * border:
        arr = arr[border:-border, border:-border]
    return (arr / 255.0).mean(axis=(0, 1))


def compute_brightness_stats(enh_path, gt_path, border=BORDER):
    """Compute exact native-resolution (mu_E, mu_G, MSE, B, R, PSNR) for a pair.

    Matches the dataset label convention: crop 8 px border on both images
    (when H, W > 16) and LANCZOS-resize enhanced to GT if shapes differ.
    """
    enh = np.asarray(Image.open(enh_path).convert('RGB'), dtype=np.float64)
    gt = np.asarray(Image.open(gt_path).convert('RGB'), dtype=np.float64)
    if border > 0 and enh.shape[0] > 2 * border and enh.shape[1] > 2 * border:
        enh = enh[border:-border, border:-border]
        gt = gt[border:-border, border:-border]
    if enh.shape != gt.shape:
        enh = np.asarray(
            Image.fromarray(enh.astype(np.uint8)).resize(
                (gt.shape[1], gt.shape[0]), Image.LANCZOS
            ),
            dtype=np.float64,
        )
    e, g = enh / 255.0, gt / 255.0
    mu_e = e.mean(axis=(0, 1))
    mu_g = g.mean(axis=(0, 1))
    mse = float(np.mean((e - g) ** 2))
    b = float(np.mean((mu_e - mu_g) ** 2))
    r = float(np.mean(((e - mu_e) - (g - mu_g)) ** 2))
    psnr = 10.0 * np.log10(1.0 / mse) if mse > 0 else 100.0
    return mu_e, mu_g, mse, b, r, psnr


def crop_log_r(enhanced, gt, border=BORDER, eps=EPS):
    """Compute crop-level log content-error target s_c = ln max(R_crop, eps).

    Used as the target of L_gdist during training (Sec. II-C): excludes an
    8-pixel border and subtracts each crop's own per-channel spatial means.
    """
    if border > 0 and enhanced.shape[-2] > 2 * border and enhanced.shape[-1] > 2 * border:
        enhanced = enhanced[..., border:-border, border:-border]
        gt = gt[..., border:-border, border:-border]
    ec = enhanced - enhanced.mean(dim=(2, 3), keepdim=True)
    gc = gt - gt.mean(dim=(2, 3), keepdim=True)
    r_crop = ((ec - gc) ** 2).mean(dim=(1, 2, 3))
    return torch.log(r_crop.clamp_min(eps))


def b_rgb(mu_e, target_rgb):
    """Exact/RGB brightness term: B = (1/3) ||mu_E - t||^2."""
    mu_e = np.asarray(mu_e, dtype=np.float64)
    target_rgb = np.asarray(target_rgb, dtype=np.float64)
    return np.mean((mu_e - target_rgb) ** 2, axis=-1)


def b_scalar(mu_e, target_scalar):
    """Scalar brightness term: B = (mean(mu_E) - t)^2."""
    mu_e = np.asarray(mu_e, dtype=np.float64)
    mean_e = mu_e.mean(axis=-1)
    t = np.asarray(target_scalar, dtype=np.float64)
    if t.ndim == mu_e.ndim and t.shape[-1] == 3:
        t = t.mean(axis=-1)
    return (mean_e - t) ** 2


def quantized_interval_center(mu_g, delta):
    """Uniform interval center t for quantized benchmark target modes (Sec. II-D).

    delta=32 -> coarse (+-16/255), delta=16 -> medium (+-8/255).
    """
    y = np.asarray(mu_g, dtype=np.float64).mean(axis=-1)
    level = np.floor(y * 255.0 / delta).astype(np.int64)
    return (level + 0.5) * delta / 255.0


def brightness_term_for_mode(mu_e, mu_g=None, mode='exact', deploy_target=0.5):
    """Compute B(mu_E, t) for a benchmark or deployment target mode."""
    if mode == 'exact':
        if mu_g is None:
            raise ValueError('exact mode requires mu_g')
        return b_rgb(mu_e, mu_g)
    if mode == 'medium':
        if mu_g is None:
            raise ValueError('medium mode requires mu_g')
        return b_scalar(mu_e, quantized_interval_center(mu_g, MEDIUM_DELTA))
    if mode == 'coarse':
        if mu_g is None:
            raise ValueError('coarse mode requires mu_g')
        return b_scalar(mu_e, quantized_interval_center(mu_g, COARSE_DELTA))
    if mode == 'deploy':
        return b_scalar(mu_e, deploy_target)
    raise ValueError(f'Unknown target mode: {mode}')


def conditioned_psnr(log_r_hat, b_term, eps=1e-12):
    """Combine analytic brightness term B and predicted log content error s_S."""
    r_hat = np.exp(np.asarray(log_r_hat, dtype=np.float64))
    total_mse = np.maximum(np.asarray(b_term, dtype=np.float64) + r_hat, eps)
    return -10.0 * np.log10(total_mse)

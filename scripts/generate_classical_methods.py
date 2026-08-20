"""Generate parameter-sweep enhanced images using classical image processing methods.

Methods:
  1. CLAHE: clip_limit x tile_size x color_space  (7x4x2 = 56 variants)
  2. Multi-Scale Retinex (MSR): sigma combos x gain  (7x7 = 49 variants)
  3. Gamma+Denoise: gamma x denoise x sharpen  (7x4x2 = 56 variants)

Each method produces ~50 variants per image, with PSNR and log-MSE computed
against ground-truth.

Usage examples:

  # RealX3D-style layout ({scene}/train/ and {scene}/val/)
  python scripts/generate_classical_methods.py \\
      --data_root /path/to/RealX3D/lowlight \\
      --scenes Chocolate Cupcake GearWorks \\
      --low_subdir train --gt_subdir val \\
      --output_dir data/generated/realx3d \\
      --output data/generated/manifest_classical.json \\
      --methods clahe msr gamma_denoise

  # LOM-style layout ({scene}/low/ and {scene}/high/)
  python scripts/generate_classical_methods.py \\
      --data_root /path/to/LOM_full \\
      --scenes bike buu chair shrub sofa \\
      --low_subdir low --gt_subdir high \\
      --output_dir data/generated/lom \\
      --output data/generated/manifest_classical_lom.json

  # Custom directories (bypass data_root/scene layout)
  python scripts/generate_classical_methods.py \\
      --low_dir /path/to/low_images \\
      --gt_dir /path/to/gt_images \\
      --output_dir data/generated/custom \\
      --output data/generated/manifest_custom.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ─────────────────────────── helpers ───────────────────────────


def natural_key(name: str):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', name)]


def list_images(path: Path) -> list[str]:
    exts = {'.jpg', '.jpeg', '.png'}
    return sorted([p.name for p in path.iterdir() if p.suffix.lower() in exts], key=natural_key)


def compute_psnr_logmse(enhanced: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Compute PSNR and log-MSE with 8-pixel border crop."""
    enh = enhanced.astype(np.float64)
    ref = gt.astype(np.float64)
    if enh.shape[0] > 16 and enh.shape[1] > 16:
        enh = enh[8:-8, 8:-8]
        ref = ref[8:-8, 8:-8]
    if enh.shape != ref.shape:
        enh = cv2.resize(enh, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    mse = np.mean((enh - ref) ** 2)
    psnr = 100.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)
    log_mse = float(np.log(mse / (255.0 ** 2) + 1e-6))
    return float(psnr), log_mse


# ─────────────────────── CLAHE ───────────────────────────

CLAHE_GRID = {
    'clip_limit': [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0],
    'tile_size': [4, 8, 16, 32],
    'color_space': ['lab', 'hsv'],
}


def apply_clahe(img_bgr: np.ndarray, clip_limit: float, tile_size: int,
                color_space: str) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    if color_space == 'lab':
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:  # hsv
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def clahe_param_list() -> list[dict]:
    params = []
    for cl, ts, cs in product(CLAHE_GRID['clip_limit'], CLAHE_GRID['tile_size'],
                               CLAHE_GRID['color_space']):
        params.append({'clip_limit': cl, 'tile_size': ts, 'color_space': cs})
    return params


def clahe_param_str(p: dict) -> str:
    return f"cl{p['clip_limit']:.1f}_ts{p['tile_size']}_{p['color_space']}"


# ─────────────────── Multi-Scale Retinex ─────────────────────

MSR_GRID = {
    'sigmas': [
        [15], [80], [250],
        [15, 80], [15, 250], [80, 250],
        [15, 80, 250],
    ],
    'gain': [1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0],
    'offset': [0.0],
}


def _gpu_gaussian_blur(img_t: 'torch.Tensor', sigma: float) -> 'torch.Tensor':
    """GPU Gaussian blur using torch convolution (separable)."""
    import torch
    import torch.nn.functional as F
    # Cap kernel size to avoid OOM on large sigmas
    ksize = min(int(6 * sigma + 1) | 1, 501)
    x = torch.arange(ksize, dtype=torch.float32, device=img_t.device) - ksize // 2
    kernel_1d = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    pad = ksize // 2
    # Blur height
    k_h = kernel_1d.view(1, 1, -1, 1).expand(3, -1, -1, -1)
    out = F.conv2d(F.pad(img_t, (0, 0, pad, pad), mode='reflect'), k_h, groups=3)
    # Blur width
    k_w = kernel_1d.view(1, 1, 1, -1).expand(3, -1, -1, -1)
    out = F.conv2d(F.pad(out, (pad, pad, 0, 0), mode='reflect'), k_w, groups=3)
    return out


def apply_msr(img_bgr: np.ndarray, sigmas: list[float], gain: float,
              offset: float) -> np.ndarray:
    import torch
    h, w = img_bgr.shape[:2]
    use_gpu = torch.cuda.is_available()
    img_f = img_bgr.astype(np.float32) + 1.0

    if use_gpu:
        device = torch.device('cuda:0')
        img_t = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0).to(device)
        retinex = torch.zeros_like(img_t)
        log_img = torch.log10(img_t)
        for sigma in sigmas:
            blurred = _gpu_gaussian_blur(img_t, sigma)
            retinex += log_img - torch.log10(blurred + 1.0)
        retinex /= len(sigmas)
        retinex = retinex * gain + offset
        result = retinex.squeeze(0).permute(1, 2, 0).cpu().numpy()
    else:
        # CPU fallback for large images
        retinex = np.zeros_like(img_f, dtype=np.float64)
        log_img = np.log10(img_f.astype(np.float64))
        for sigma in sigmas:
            blurred = cv2.GaussianBlur(img_f, (0, 0), sigma)
            retinex += log_img - np.log10(blurred.astype(np.float64) + 1.0)
        retinex /= len(sigmas)
        result = (retinex * gain + offset).astype(np.float32)
    for c in range(3):
        channel = result[:, :, c]
        lo, hi = np.percentile(channel, [1, 99])
        if hi - lo < 1e-6:
            hi = lo + 1
        result[:, :, c] = (channel - lo) / (hi - lo) * 255.0

    return np.clip(result, 0, 255).astype(np.uint8)


def msr_param_list() -> list[dict]:
    params = []
    for sigmas, gain, offset in product(MSR_GRID['sigmas'], MSR_GRID['gain'], MSR_GRID['offset']):
        params.append({'sigmas': sigmas, 'gain': gain, 'offset': offset})
    return params


def msr_param_str(p: dict) -> str:
    sig_str = '_'.join(str(s) for s in p['sigmas'])
    return f"s{sig_str}_g{p['gain']:.1f}_o{p['offset']:.1f}"


# ──────────────── Gamma + Denoise pipeline ────────────────────

GD_GRID = {
    'gamma': [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0],
    'denoise': [0, 5, 10, 15],
    'sharpen': [0.0, 0.5],
}


def apply_gamma_denoise(img_bgr: np.ndarray, gamma: float, denoise: int,
                        sharpen: float) -> np.ndarray:
    # Gamma correction (fast numpy)
    lut = np.array([((i / 255.0) ** (1.0 / max(gamma, 0.01))) * 255.0
                     for i in range(256)], dtype=np.uint8)
    result = cv2.LUT(img_bgr, lut)

    # Bilateral denoise (CPU, but fast with small d)
    if denoise > 0:
        result = cv2.bilateralFilter(result, d=5, sigmaColor=denoise * 5.0,
                                     sigmaSpace=denoise * 2.0)

    # Sharpening
    if sharpen > 0:
        blurred = cv2.GaussianBlur(result, (0, 0), 1.5)
        result = cv2.addWeighted(result, 1.0 + sharpen, blurred, -sharpen, 0)
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result


def gd_param_list() -> list[dict]:
    params = []
    for gamma, denoise, sharpen in product(GD_GRID['gamma'], GD_GRID['denoise'],
                                            GD_GRID['sharpen']):
        params.append({'gamma': gamma, 'denoise': denoise, 'sharpen': sharpen})
    return params


def gd_param_str(p: dict) -> str:
    return f"g{p['gamma']:.2f}_d{p['denoise']}_s{p['sharpen']:.1f}"


# ──────────────── Generic processing ────────────────────

METHOD_REGISTRY = {
    'clahe': {
        'apply': apply_clahe,
        'params': clahe_param_list,
        'param_str': clahe_param_str,
    },
    'msr': {
        'apply': apply_msr,
        'params': msr_param_list,
        'param_str': msr_param_str,
    },
    'gamma_denoise': {
        'apply': apply_gamma_denoise,
        'params': gd_param_list,
        'param_str': gd_param_str,
    },
}


def process_scene(scene_name: str, low_dir: Path, gt_dir: Path, out_base: Path,
                  method_name: str, overwrite: bool = False) -> list[dict]:
    """Process one scene with one method, all parameter variants."""
    reg = METHOD_REGISTRY[method_name]
    apply_fn = reg['apply']
    param_list = reg['params']()
    param_str_fn = reg['param_str']

    low_files = list_images(low_dir)
    gt_files = set(list_images(gt_dir))

    results = []
    for params in tqdm(param_list, desc=f'{method_name}@{scene_name}', leave=False):
        pstr = param_str_fn(params)
        variant_dir = out_base / f'{method_name}_{pstr}'
        variant_dir.mkdir(parents=True, exist_ok=True)

        for name in low_files:
            if name not in gt_files:
                continue

            out_path = variant_dir / name
            gt_path = gt_dir / name

            if out_path.exists() and not overwrite:
                # Just compute metrics from saved file
                enh = cv2.imread(str(out_path))
                gt = cv2.imread(str(gt_path))
                if enh is None or gt is None:
                    continue
            else:
                low_img = cv2.imread(str(low_dir / name))
                gt = cv2.imread(str(gt_path))
                if low_img is None or gt is None:
                    continue
                enh = apply_fn(low_img, **params)
                cv2.imwrite(str(out_path), enh)

            psnr, log_mse = compute_psnr_logmse(enh, gt)
            results.append({
                'scene': scene_name,
                'image': name,
                'low_path': os.path.relpath(str(low_dir / name)),
                'gt_path': os.path.relpath(str(gt_path)),
                'enhanced_path': os.path.relpath(str(out_path)),
                'method': method_name,
                'params': params,
                'psnr': psnr,
                'log_mse': log_mse,
            })

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Generate parameter-sweep enhanced images using classical methods.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Data layout arguments
    parser.add_argument('--data_root', type=str, default=None,
                        help='Base directory containing scene subdirectories. '
                             'Each scene is at {data_root}/{scene}/{low_subdir} and '
                             '{data_root}/{scene}/{gt_subdir}.')
    parser.add_argument('--scenes', nargs='+', default=None,
                        help='Scene names (subdirectories under data_root). '
                             'Required when using --data_root.')
    parser.add_argument('--low_subdir', type=str, default='low',
                        help='Subdirectory name for low-light images within each scene '
                             '(default: low)')
    parser.add_argument('--gt_subdir', type=str, default='high',
                        help='Subdirectory name for ground-truth images within each scene '
                             '(default: high)')

    # Direct directory specification (alternative to data_root + scenes)
    parser.add_argument('--low_dir', type=str, default=None,
                        help='Direct path to low-light images (overrides data_root/scenes)')
    parser.add_argument('--gt_dir', type=str, default=None,
                        help='Direct path to ground-truth images (overrides data_root/scenes)')

    # Output arguments
    parser.add_argument('--output_dir', type=str, default='data/generated',
                        help='Base directory for saving enhanced images (default: data/generated)')
    parser.add_argument('--output', type=str, default='data/generated/manifest_classical.json',
                        help='Path for the output manifest JSON file')

    # Processing arguments
    parser.add_argument('--methods', nargs='+', default=['clahe', 'msr', 'gamma_denoise'],
                        choices=list(METHOD_REGISTRY),
                        help='Enhancement methods to apply (default: all)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Regenerate images even if they already exist')

    args = parser.parse_args()

    # Validate arguments
    if args.low_dir and args.gt_dir:
        # Direct directory mode: single scene
        scene_configs = [('custom', Path(args.low_dir), Path(args.gt_dir),
                          Path(args.output_dir))]
    elif args.data_root:
        if not args.scenes:
            parser.error('--scenes is required when using --data_root')
        data_root = Path(args.data_root)
        scene_configs = []
        for scene_name in args.scenes:
            low_dir = data_root / scene_name / args.low_subdir
            gt_dir = data_root / scene_name / args.gt_subdir
            out_base = Path(args.output_dir) / scene_name
            scene_configs.append((scene_name, low_dir, gt_dir, out_base))
    else:
        parser.error('Either --data_root (with --scenes) or both --low_dir and --gt_dir '
                     'must be specified.')

    all_results = []

    for method_name in args.methods:
        param_list = METHOD_REGISTRY[method_name]['params']()
        print(f'\n=== {method_name}: {len(param_list)} parameter variants ===')

        for scene_name, low_dir, gt_dir, out_base in scene_configs:
            if not low_dir.exists():
                print(f'  Skipping {scene_name}: {low_dir} not found')
                continue

            results = process_scene(
                scene_name, low_dir, gt_dir, out_base,
                method_name, overwrite=args.overwrite,
            )
            n = len(results)
            if n > 0:
                psnrs = [r['psnr'] for r in results]
                print(f'  {scene_name}: {n} samples, '
                      f'PSNR={np.mean(psnrs):.2f}+/-{np.std(psnrs):.2f} '
                      f'[{np.min(psnrs):.1f}, {np.max(psnrs):.1f}]')
            all_results.extend(results)

    # Save manifest
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Summary
    mc = Counter(r['method'] for r in all_results)
    print(f'\nTotal: {len(all_results)} samples')
    for m, c in mc.most_common():
        print(f'  {m}: {c}')
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main()

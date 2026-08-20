"""Generate CIDNet parameter-sweep enhanced images.

Runs HVI-CIDNet inference with multiple weight files and a grid of internal
parameters (gamma, alpha, alpha_s), producing enhanced variants for each
input image with PSNR and log-MSE computed against ground truth.

Parameter grid: 4 gammas x 3 alphas x 3 alpha_s = 36 variants per weight file.

Usage:

  python scripts/generate_cidnet.py \\
      --data_root /path/to/RealX3D/lowlight \\
      --scenes Chocolate Cupcake GearWorks \\
      --low_subdir train --gt_subdir val \\
      --cidnet_root baselines/HVI-CIDNet \\
      --cidnet_weights_dir baselines/HVI-CIDNet/weights \\
      --output_dir data/generated/realx3d \\
      --output data/generated/manifest_cidnet.json

  # Custom directories (bypass data_root/scene layout)
  python scripts/generate_cidnet.py \\
      --low_dir /path/to/low_images \\
      --gt_dir /path/to/gt_images \\
      --cidnet_root baselines/HVI-CIDNet \\
      --output_dir data/generated/custom \\
      --output data/generated/manifest_cidnet_custom.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


# ─────────────────────────── parameter grids ───────────────────────────

GAMMAS = [0.80, 1.00, 1.15, 1.30]
ALPHAS = [0.80, 1.00, 1.30]
ALPHA_SS = [0.80, 1.00, 1.20]


# ─────────────────────────── helpers ───────────────────────────


def compute_psnr_logmse(enh_np: np.ndarray, gt_np: np.ndarray) -> tuple[float, float]:
    """Compute PSNR and log-MSE with 8-pixel border crop."""
    enh = enh_np.astype(np.float64)
    gt = gt_np.astype(np.float64)
    if enh.shape[0] > 16 and enh.shape[1] > 16:
        enh = enh[8:-8, 8:-8]
        gt = gt[8:-8, 8:-8]
    mse = np.mean((enh - gt) ** 2)
    psnr = 100.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)
    log_mse = float(np.log(mse / (255.0 ** 2) + 1e-6))
    return float(psnr), log_mse


def list_images(path: Path) -> list[str]:
    exts = {'.jpg', '.jpeg', '.png'}
    return sorted([p.name for p in path.iterdir() if p.suffix.lower() in exts])


def discover_weights(weights_dir: Path) -> dict[str, str]:
    """Find all .pth weight files in the given directory.

    Returns a dict mapping short name (filename without extension) to full path.
    """
    weights = {}
    if not weights_dir.exists():
        return weights
    for p in sorted(weights_dir.iterdir()):
        if p.suffix == '.pth':
            weights[p.stem] = str(p)
    return weights


# ─────────────────────────── main ───────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description='Generate CIDNet parameter-sweep enhanced images.',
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
    parser.add_argument('--low_subdir', type=str, default='train',
                        help='Subdirectory name for low-light images within each scene '
                             '(default: train)')
    parser.add_argument('--gt_subdir', type=str, default='val',
                        help='Subdirectory name for ground-truth images within each scene '
                             '(default: val)')

    # Direct directory specification (alternative to data_root + scenes)
    parser.add_argument('--low_dir', type=str, default=None,
                        help='Direct path to low-light images (overrides data_root/scenes)')
    parser.add_argument('--gt_dir', type=str, default=None,
                        help='Direct path to ground-truth images (overrides data_root/scenes)')

    # CIDNet arguments
    parser.add_argument('--cidnet_root', type=str, default='baselines/HVI-CIDNet',
                        help='Path to HVI-CIDNet repository root (for importing the model)')
    parser.add_argument('--cidnet_weights_dir', type=str, default='baselines/HVI-CIDNet/weights',
                        help='Directory containing CIDNet .pth weight files '
                             '(default: baselines/HVI-CIDNet/weights)')

    # Output arguments
    parser.add_argument('--output_dir', type=str, default='data/generated',
                        help='Base directory for saving enhanced images (default: data/generated)')
    parser.add_argument('--output', type=str, default='data/generated/manifest_cidnet.json',
                        help='Path for the output manifest JSON file')

    # Processing arguments
    parser.add_argument('--overwrite', action='store_true',
                        help='Regenerate images even if they already exist')

    args = parser.parse_args()

    # Import CIDNet from the specified root
    cidnet_root = os.path.abspath(args.cidnet_root)
    sys.path.insert(0, cidnet_root)
    from net.CIDNet import CIDNet  # noqa: E402

    # Validate arguments and build scene configs
    if args.low_dir and args.gt_dir:
        scene_configs = [('custom', Path(args.low_dir), Path(args.gt_dir))]
    elif args.data_root:
        if not args.scenes:
            parser.error('--scenes is required when using --data_root')
        data_root = Path(args.data_root)
        scene_configs = []
        for scene_name in args.scenes:
            low_dir = data_root / scene_name / args.low_subdir
            gt_dir = data_root / scene_name / args.gt_subdir
            scene_configs.append((scene_name, low_dir, gt_dir))
    else:
        parser.error('Either --data_root (with --scenes) or both --low_dir and --gt_dir '
                     'must be specified.')

    # Discover weight files
    weights = discover_weights(Path(args.cidnet_weights_dir))
    if not weights:
        print(f'ERROR: No .pth files found in {args.cidnet_weights_dir}')
        sys.exit(1)
    print(f'Found {len(weights)} weight file(s): {", ".join(weights.keys())}')

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    to_tensor = transforms.ToTensor()
    output_base = Path(args.output_dir)
    all_results = []

    param_combos = list(product(GAMMAS, ALPHAS, ALPHA_SS))

    for weight_name, weight_path in weights.items():
        print(f'\n=== Loading CIDNet {weight_name} ===')
        model = CIDNet().to(device)
        ckpt = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(ckpt)
        model.eval()

        print(f'  {len(param_combos)} parameter combinations per image')

        for scene_name, low_dir, gt_dir in scene_configs:
            if not low_dir.exists():
                print(f'  Skipping {scene_name}: {low_dir} not found')
                continue

            low_files = list_images(low_dir)
            gt_files = set(list_images(gt_dir))

            pbar = tqdm(param_combos, desc=f'{weight_name}@{scene_name}', leave=False)
            for gamma, alpha, alpha_s in pbar:
                pstr = f'cidnet_{weight_name}_g{gamma:.2f}_a{alpha:.2f}_as{alpha_s:.2f}'
                out_dir = output_base / scene_name / pstr
                out_dir.mkdir(parents=True, exist_ok=True)

                for name in low_files:
                    if name not in gt_files:
                        continue
                    out_path = out_dir / name

                    if out_path.exists() and not args.overwrite:
                        # Just compute metrics from saved file
                        enh_np = np.array(Image.open(out_path).convert('RGB'))
                        gt_np = np.array(Image.open(gt_dir / name).convert('RGB'))
                    else:
                        # Run CIDNet
                        low_img = Image.open(low_dir / name).convert('RGB')
                        gt_np = np.array(Image.open(gt_dir / name).convert('RGB'))
                        inp = to_tensor(low_img).unsqueeze(0).to(device)

                        # Set CIDNet parameters via model internals
                        model.trans.gated2 = True
                        model.trans.alpha = alpha
                        model.trans.gated = True
                        model.trans.alpha_s = alpha_s

                        # Pad to multiple of 8
                        _, _, h0, w0 = inp.shape
                        pad_h = (8 - h0 % 8) % 8
                        pad_w = (8 - w0 % 8) % 8
                        if pad_h > 0 or pad_w > 0:
                            inp_padded = torch.nn.functional.pad(
                                inp, (0, pad_w, 0, pad_h), mode='reflect')
                        else:
                            inp_padded = inp

                        with torch.inference_mode():
                            out = model(inp_padded ** gamma)
                        out = out[:, :, :h0, :w0].clamp(0, 1)

                        # Reset model state
                        model.trans.gated = False
                        model.trans.gated2 = False

                        enh_t = out.squeeze(0).cpu()
                        enh_np = (enh_t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                        Image.fromarray(enh_np).save(out_path)

                    psnr, log_mse = compute_psnr_logmse(enh_np, gt_np)
                    all_results.append({
                        'scene': scene_name,
                        'image': name,
                        'low_path': os.path.relpath(str(low_dir / name)),
                        'gt_path': os.path.relpath(str(gt_dir / name)),
                        'enhanced_path': os.path.relpath(str(out_path)),
                        'method': f'cidnet_{weight_name}',
                        'params': {'gamma': gamma, 'alpha': alpha, 'alpha_s': alpha_s},
                        'psnr': psnr,
                        'log_mse': log_mse,
                    })

            n = sum(1 for r in all_results if r['scene'] == scene_name
                    and r['method'] == f'cidnet_{weight_name}')
            psnrs = [r['psnr'] for r in all_results if r['scene'] == scene_name
                     and r['method'] == f'cidnet_{weight_name}']
            if psnrs:
                print(f'  {scene_name}/{weight_name}: {n} samples, '
                      f'PSNR={np.mean(psnrs):.2f}+/-{np.std(psnrs):.2f}')

        del model
        torch.cuda.empty_cache()

    # Save manifest
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nSaved {out_path}: {len(all_results)} samples')


if __name__ == '__main__':
    main()

"""Evaluate brightness-conditioned BlindPSNR v2.0 across one or all 18 test pools.

Implements the exact evaluation protocol of Sec. II-D and Sec. III-A--III-B:
  - Evaluates whole images resized to 384x384 to predict log content error s_S
  - Combines R_hat = exp(s_S) with analytic B(mu_E, t) under:
      * coarse : +-16/255 quantized target interval center (delta = 32/255)
      * medium : +-8/255  quantized target interval center (delta = 16/255)
      * exact  : reference channel means mu_G (GT-mean evaluation)
      * deploy : fixed scalar default t = 0.5 (no reference required)
  - Reports Selection Regret (dB), Top-1@0.1 dB (%), MAE, RMSE, Bias, and PLCC.

Usage (single pool):
    python scripts/evaluate_conditional.py \
        --manifest data/splits_r1/eval_pools/RealX3D_MilkCookie.json.gz \
        --stats data/splits_r1/eval_stats/RealX3D_MilkCookie.npz \
        --dataset_root /path/to/datasets \
        --model_ckpt checkpoints/blindpsnr_r1_seed42.pth \
        --output_dir results/eval_r1

Usage (all 18 pools):
    python scripts/evaluate_conditional.py \
        --pools_index data/splits_r1/pools_index.json \
        --dataset_root /path/to/datasets \
        --model_ckpt checkpoints/blindpsnr_r1_seed42.pth \
        --output_dir results/eval_18pools
"""

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.brightness import (
    brightness_term_for_mode,
    conditioned_psnr,
    load_manifest,
)
from src.dataset import NRPSNRDataset
from src.model import build_blindpsnr

TOP1_TOL_DB = 0.1


def group_indices(rows):
    groups = OrderedDict()
    for i, r in enumerate(rows):
        groups.setdefault((r['scene'], r['image']), []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in groups.values() if len(v) >= 2]


def summarize_scores(pred_psnr, gt_psnr, groups):
    regrets, top1 = [], []
    for idx in groups:
        oracle = float(gt_psnr[idx].max())
        sel = idx[int(np.argmax(pred_psnr[idx]))]
        reg = oracle - float(gt_psnr[sel])
        regrets.append(reg)
        top1.append(float(abs(reg) < TOP1_TOL_DB))
    err = pred_psnr - gt_psnr
    plcc = float(np.corrcoef(pred_psnr, gt_psnr)[0, 1]) if len(pred_psnr) > 2 else float('nan')
    return {
        'regret': float(np.mean(regrets)),
        'top1': 100.0 * float(np.mean(top1)),
        'mae': float(np.mean(np.abs(err))),
        'rmse': float(np.sqrt(np.mean(err ** 2))),
        'bias': float(np.mean(err)),
        'plcc': plcc,
        'n_images': len(groups),
        'n_candidates': len(gt_psnr),
    }


def predict_log_r(model, manifest_path, dataset_root, eval_size, batch_size, num_workers, device):
    ds = NRPSNRDataset(
        manifest_path,
        crop_size=eval_size,
        mode='val',
        return_dense_target=False,
        pair_sampling=False,
        dataset_root=dataset_root,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
    )
    preds = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=Path(manifest_path).stem, leave=False):
            enhanced = batch['enhanced'].to(device, non_blocking=True)
            low = batch['low'].to(device, non_blocking=True)
            out = model(enhanced, low)
            preds.append(out['log_mse'].float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def eval_pool(rows, stats, log_r_hat, modes, deploy_target):
    groups = group_indices(rows)
    gt_psnr = np.asarray(stats['label'], dtype=np.float64)
    mu_e = np.asarray(stats['mu_c'], dtype=np.float64)
    mu_g = np.asarray(stats['mu_g'], dtype=np.float64)
    res = {}
    for mode in modes:
        b_term = brightness_term_for_mode(mu_e, mu_g, mode=mode, deploy_target=deploy_target)
        p_hat = conditioned_psnr(log_r_hat, b_term)
        # In deployment mode, ground-truth reference brightness is absent; evaluate against
        # the target-conditioned reference PSNR: -10 log10(B(mu_E, t) + R_true)
        if mode == 'deploy':
            r_true = np.asarray(stats['r'], dtype=np.float64)
            target_gt = -10.0 * np.log10(np.maximum(b_term + r_true, 1e-12))
            res[mode] = {
                'blindpsnr': summarize_scores(p_hat, target_gt, groups),
                'brightness_only': summarize_scores(-b_term, target_gt, groups),
            }
        else:
            res[mode] = {
                'blindpsnr': summarize_scores(p_hat, gt_psnr, groups),
                'brightness_only': summarize_scores(-b_term, gt_psnr, groups),
            }
    return res


def main():
    ap = argparse.ArgumentParser(description='Evaluate BlindPSNR v2.0 (brightness-conditioned)')
    ap.add_argument('--manifest', type=str, default=None, help='Single pool manifest (.json or .json.gz)')
    ap.add_argument('--stats', type=str, default=None, help='Single pool precomputed stats (.npz)')
    ap.add_argument('--pools_index', type=str, default=None, help='JSON index listing all 18 pools')
    ap.add_argument('--dataset_root', type=str, default=None,
                    help='Replaces {DATASET_ROOT} placeholder in sanitized manifests')
    ap.add_argument('--model_ckpt', type=str, required=True)
    ap.add_argument('--output_dir', type=str, default='results/eval_r1')
    ap.add_argument('--modes', nargs='+', default=['coarse', 'medium', 'exact', 'deploy'],
                    choices=['coarse', 'medium', 'exact', 'deploy'])
    ap.add_argument('--deploy_target', type=float, default=0.5)
    ap.add_argument('--eval_size', type=int, default=384)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--no_lowlight_input', action='store_true')
    args = ap.parse_args()

    if not args.pools_index and not (args.manifest and args.stats):
        ap.error('Provide either --pools_index or both --manifest and --stats')

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_blindpsnr(
        pretrained=False,
        brightness_conditioned=True,
        no_lowlight_input=args.no_lowlight_input,
    ).to(device)
    state = torch.load(args.model_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    if args.pools_index:
        idx_path = Path(args.pools_index)
        base = idx_path.parent
        pools = json.loads(idx_path.read_text(encoding='utf-8'))['pools']
        jobs = [(p['name'], str(base / p['manifest']), str(base / p['stats'])) for p in pools]
    else:
        jobs = [(Path(args.manifest).stem.replace('.json', ''), args.manifest, args.stats)]

    per_pool = OrderedDict()
    for name, man_path, st_path in jobs:
        rows = load_manifest(man_path)
        with np.load(st_path) as z:
            stats = {k: z[k].copy() for k in z.files}
        log_r_hat = predict_log_r(
            model, man_path, args.dataset_root, args.eval_size,
            args.batch_size, args.num_workers, device,
        )
        per_pool[name] = eval_pool(rows, stats, log_r_hat, args.modes, args.deploy_target)
        np.save(out_dir / f'{name}_log_r_hat.npy', log_r_hat)

    # Equal-pool-weighted macro average across pools (matches Table II)
    macro = {}
    for mode in args.modes:
        macro[mode] = {}
        for key in ('blindpsnr', 'brightness_only'):
            macro[mode][key] = {
                m: float(np.mean([per_pool[p][mode][key][m] for p in per_pool]))
                for m in ('regret', 'top1', 'mae', 'rmse', 'bias', 'plcc')
            }

    report = {
        'model_ckpt': args.model_ckpt,
        'n_pools': len(per_pool),
        'macro_mean': macro,
        'per_pool': per_pool,
    }
    (out_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    print(f"\n{'Mode':<10} {'BlindPSNR Regret':>17} {'Top-1@0.1':>10} {'MAE':>8} {'Bias':>8} {'PLCC':>8} | {'B-only Regret':>14}")
    print('-' * 85)
    for mode in args.modes:
        bm = macro[mode]['blindpsnr']
        bo = macro[mode]['brightness_only']
        print(
            f"{mode:<10} {bm['regret']:>14.2f} dB {bm['top1']:>9.1f}% "
            f"{bm['mae']:>7.2f} {bm['bias']:>+8.2f} {bm['plcc']:>8.3f} | {bo['regret']:>11.2f} dB"
        )
    print(f"\nSaved full report to {out_dir / 'summary.json'}")


if __name__ == '__main__':
    main()

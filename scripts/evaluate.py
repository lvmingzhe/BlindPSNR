"""Evaluate NR-PSNR model: compute PLCC, SRCC, RMSE, Top-1, Top-5, Regret.

Usage:
    python scripts/evaluate.py \
        --manifest data/generated/test.json \
        --model_ckpt checkpoints/student/best_student.pth \
        --output_dir results/eval
"""

import os
import sys
import json
import argparse
from collections import defaultdict

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import DLESModel
from src.analytic_teacher import AnalyticTeacher
from src.dataset import NRPSNRDataset


def evaluate_model(model, data_loader, device, is_teacher=False, no_lowlight_input=False):
    """Run model on all data, return predictions and GT."""
    model.eval()
    all_preds = []
    all_gts = []
    all_scenes = []
    all_images = []
    all_methods = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            enhanced = batch['enhanced'].to(device)
            low = enhanced if no_lowlight_input else batch['low'].to(device)

            if is_teacher:
                gt = batch['gt'].to(device)
                pred = model(enhanced, gt)
            else:
                pred = model(enhanced, low)
            psnr_pred = -4.34294 * pred['log_mse'].cpu().numpy()
            psnr_gt = batch['psnr'].numpy()

            all_preds.extend(psnr_pred.tolist())
            all_gts.extend(psnr_gt.tolist())
            all_scenes.extend(batch['scene'])
            all_images.extend(batch['image'])
            all_methods.extend(batch['method'])

    return {
        'psnr_pred': np.array(all_preds),
        'psnr_gt': np.array(all_gts),
        'scenes': all_scenes,
        'images': all_images,
        'methods': all_methods,
    }


def compute_global_metrics(psnr_pred, psnr_gt):
    """Compute PLCC, SRCC, RMSE."""
    plcc = np.corrcoef(psnr_pred, psnr_gt)[0, 1]
    srcc, _ = stats.spearmanr(psnr_pred, psnr_gt)
    rmse = np.sqrt(np.mean((psnr_pred - psnr_gt) ** 2))
    return {'plcc': float(plcc), 'srcc': float(srcc), 'rmse': float(rmse)}


def compute_selection_metrics(results):
    """Compute Top-1, Top-5 selection accuracy and PSNR regret per scene+image."""
    # Group by scene+image
    groups = defaultdict(list)
    for i in range(len(results['psnr_pred'])):
        key = f"{results['scenes'][i]}_{results['images'][i]}"
        groups[key].append({
            'pred': results['psnr_pred'][i],
            'gt': results['psnr_gt'][i],
            'method': results['methods'][i],
        })

    top1_correct = 0
    top5_correct = 0
    regrets = []
    n_groups = 0

    for key, candidates in groups.items():
        if len(candidates) < 2:
            continue
        n_groups += 1

        # Sort by predicted PSNR (descending)
        sorted_pred = sorted(candidates, key=lambda x: x['pred'], reverse=True)
        # Sort by GT PSNR (descending)
        sorted_gt = sorted(candidates, key=lambda x: x['gt'], reverse=True)

        # Oracle best
        oracle_psnr = sorted_gt[0]['gt']

        # Top-1: is the predicted best actually the GT best?
        pred_best_gt = sorted_pred[0]['gt']
        if abs(pred_best_gt - oracle_psnr) < 0.1:
            top1_correct += 1

        # Top-5: is the GT best in top-5 predictions?
        top5_gts = {c['gt'] for c in sorted_pred[:5]}
        if oracle_psnr in top5_gts or any(abs(g - oracle_psnr) < 0.1 for g in top5_gts):
            top5_correct += 1

        # Regret: oracle - predicted_best_gt
        regret = oracle_psnr - pred_best_gt
        regrets.append(regret)

    if n_groups == 0:
        return {}

    return {
        'top1_acc': float(top1_correct / n_groups),
        'top5_acc': float(top5_correct / n_groups),
        'mean_regret': float(np.mean(regrets)),
        'median_regret': float(np.median(regrets)),
        'max_regret': float(np.max(regrets)),
        'n_groups': n_groups,
    }


def compute_per_method_metrics(results):
    """Compute metrics broken down by enhancement method."""
    methods = defaultdict(lambda: {'pred': [], 'gt': []})
    for i in range(len(results['psnr_pred'])):
        m = results['methods'][i]
        methods[m]['pred'].append(results['psnr_pred'][i])
        methods[m]['gt'].append(results['psnr_gt'][i])

    method_metrics = {}
    for method, data in methods.items():
        pred = np.array(data['pred'])
        gt = np.array(data['gt'])
        if len(pred) > 2:
            method_metrics[method] = compute_global_metrics(pred, gt)
            method_metrics[method]['n_samples'] = len(pred)

    return method_metrics


def compute_bright_low_heuristic(manifest_path, low_bright_threshold=0.20):
    """For images with bright low-light references, compute a heuristic score.

    When the low-light image is already bright (mean > threshold), the
    student model's cross-attention fails because it learned the spurious
    correlation "large |enhanced - low| = good quality".  For bright scenes,
    the correct heuristic is the opposite: minimal change from low = best.

    Returns a dict mapping sample index → heuristic PSNR-like score,
    only for samples whose low image exceeds the brightness threshold.
    """
    import numpy as np
    from PIL import Image

    with open(manifest_path) as f:
        data = json.load(f)

    # Cache low brightness per image
    low_brightness = {}
    for s in data:
        if s['image'] not in low_brightness:
            low = np.array(Image.open(s['low_path'])).astype(np.float32) / 255.0
            low_brightness[s['image']] = float(low.mean())

    heuristic = {}
    for i, s in enumerate(data):
        if low_brightness[s['image']] <= low_bright_threshold:
            continue
        enh = np.array(Image.open(s['enhanced_path'])).astype(np.float32) / 255.0
        low = np.array(Image.open(s['low_path'])).astype(np.float32) / 255.0
        mse = np.mean((enh - low) ** 2)
        heuristic[i] = float(-10.0 * np.log10(mse + 1e-6))

    n_bright = len(set(s['image'] for i, s in enumerate(data) if i in heuristic))
    return heuristic, low_brightness, n_bright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--model_ckpt', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='results/eval')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--crop_size', type=int, default=512)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--no_lowlight_input', action='store_true',
                        help='Feed enhanced as the reference branch (for models '
                             'trained with --no_lowlight_input, e.g. M0).')
    parser.add_argument('--is_teacher', action='store_true')
    parser.add_argument('--teacher_mode', type=str, default='learned', choices=['learned', 'analytic'])
    parser.add_argument('--use_nr_quality_features', action='store_true')
    parser.add_argument('--use_error_aware_pool', action='store_true')
    parser.add_argument('--use_diff_branch', action='store_true')
    parser.add_argument('--fusion_mode', type=str, default='cross_attn',
                        choices=['cross_attn', 'early_concat', 'feat_diff',
                                 'feat_concat', 'siamese_pool', 'single'])
    parser.add_argument('--use_input_norm', action='store_true',
                        help='Model uses learnable InstanceNorm2d before backbone.')
    parser.add_argument('--bright_low_hybrid', action='store_true',
                        help='Use heuristic fallback for images with bright low-light refs')
    parser.add_argument('--bright_low_threshold', type=float, default=0.20,
                        help='Low image mean brightness threshold for hybrid mode')
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    if args.is_teacher and args.teacher_mode == 'analytic':
        model = AnalyticTeacher().to(device)
        model.eval()
        print('Using analytic FR teacher (no checkpoint required)')
    else:
        if not args.model_ckpt:
            raise ValueError('--model_ckpt is required unless --is_teacher --teacher_mode analytic is used')
        model = DLESModel(
            is_teacher=args.is_teacher, pretrained=False,
            use_nr_quality_features=args.use_nr_quality_features,
            use_error_aware_pool=args.use_error_aware_pool,
            use_diff_branch=args.use_diff_branch,
            use_input_norm=getattr(args, 'use_input_norm', False),
            fusion_mode=getattr(args, 'fusion_mode', 'cross_attn'),
        ).to(device)
        model.load_state_dict(torch.load(args.model_ckpt, map_location=device))
        model.eval()
        print(f"Model loaded from {args.model_ckpt}")

    # Data
    dataset = NRPSNRDataset(
        args.manifest, crop_size=args.crop_size, mode='val',
        return_dense_target=False, pair_sampling=False
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    print(f"Evaluating on {len(dataset)} samples")

    # Run evaluation
    results = evaluate_model(model, loader, device, is_teacher=args.is_teacher,
                             no_lowlight_input=args.no_lowlight_input)

    # Hybrid mode: replace predictions for bright-low images with heuristic
    if args.bright_low_hybrid and not args.is_teacher:
        heuristic, low_bri, n_bright_images = compute_bright_low_heuristic(
            args.manifest, args.bright_low_threshold)
        if heuristic:
            print(f"\nBright-low hybrid mode: {n_bright_images} bright images, "
                  f"{len(heuristic)} samples replaced (threshold={args.bright_low_threshold})")
            for idx, score in heuristic.items():
                results['psnr_pred'][idx] = score

    # Compute metrics
    global_metrics = compute_global_metrics(results['psnr_pred'], results['psnr_gt'])
    selection_metrics = compute_selection_metrics(results)
    method_metrics = compute_per_method_metrics(results)

    # Compile report
    report = {
        'model': 'analytic_teacher' if (args.is_teacher and args.teacher_mode == 'analytic') else args.model_ckpt,
        'manifest': args.manifest,
        'n_samples': len(results['psnr_pred']),
        'bright_low_hybrid': args.bright_low_hybrid,
        'bright_low_threshold': args.bright_low_threshold if args.bright_low_hybrid else None,
        'global_metrics': global_metrics,
        'selection_metrics': selection_metrics,
        'per_method_metrics': method_metrics,
    }

    # Print
    print(f"\n{'='*60}")
    print("GLOBAL METRICS")
    print(f"  PLCC: {global_metrics['plcc']:.4f}")
    print(f"  SRCC: {global_metrics['srcc']:.4f}")
    print(f"  RMSE: {global_metrics['rmse']:.2f} dB")

    if selection_metrics:
        print(f"\nSELECTION METRICS ({selection_metrics.get('n_groups', 0)} groups)")
        print(f"  Top-1 Accuracy: {selection_metrics.get('top1_acc', 0):.2%}")
        print(f"  Top-5 Accuracy: {selection_metrics.get('top5_acc', 0):.2%}")
        print(f"  Mean Regret: {selection_metrics.get('mean_regret', 0):.3f} dB")
        print(f"  Median Regret: {selection_metrics.get('median_regret', 0):.3f} dB")

    print(f"\nPER-METHOD METRICS")
    for method, metrics in sorted(method_metrics.items()):
        print(f"  {method}: PLCC={metrics['plcc']:.4f}, SRCC={metrics['srcc']:.4f}, "
              f"RMSE={metrics['rmse']:.2f}, n={metrics['n_samples']}")

    # Save
    report_path = os.path.join(args.output_dir, 'evaluation_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {report_path}")

    # Save predictions for analysis
    preds_path = os.path.join(args.output_dir, 'predictions.json')
    preds = [
        {
            'scene': results['scenes'][i],
            'image': results['images'][i],
            'method': results['methods'][i],
            'psnr_pred': float(results['psnr_pred'][i]),
            'psnr_gt': float(results['psnr_gt'][i]),
        }
        for i in range(len(results['psnr_pred']))
    ]
    with open(preds_path, 'w') as f:
        json.dump(preds, f, indent=2)


if __name__ == '__main__':
    main()

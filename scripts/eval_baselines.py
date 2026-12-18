"""Evaluate NR-IQA baselines (NIQE, BRISQUE, MUSIQ, etc.) on test set.

Uses pyiqa library for all metric computation. The score direction of each metric
is taken from pyiqa's ``lower_better`` attribute (no ground truth is used), and
lower-is-better scores are negated before any statistic, so that every reported
correlation and every selection uses "higher = better".

Usage:
    python scripts/eval_baselines.py \
        --manifest data/splits/test_heldout.json \
        --output_dir results/baselines

    # re-analyze an existing score file without recomputing the scores
    python scripts/eval_baselines.py \
        --scores results/baselines/baseline_scores.json \
        --output_dir results/baselines
"""

import os
import json
import argparse
from collections import defaultdict

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from scipy import stats

import pyiqa

# The 7 pyiqa NR-IQA baselines (Supplementary Table S-II also evaluates three
# 2025-2026 methods using their official releases: A-FINE, MA-CLIP, and FGResQ).
PAPER_METRICS = ['niqe', 'brisque', 'piqe', 'musiq', 'maniqa', 'hyperiqa', 'topiq_nr']


def lower_better_of(metric_name):
    """Score direction defined by pyiqa (e.g. NIQE, BRISQUE, PIQE: lower is better)."""
    from pyiqa.default_model_configs import DEFAULT_CONFIGS
    return bool(DEFAULT_CONFIGS[metric_name].get('lower_better', False))


def compute_nr_iqa_scores(manifest, metrics_list, device, batch_size=1):
    """Compute NR-IQA scores for all enhanced images (raw pyiqa scores)."""
    # Load metric models
    metric_models = {}
    for metric_name in metrics_list:
        try:
            metric_models[metric_name] = pyiqa.create_metric(
                metric_name, device=device
            )
            print(f"  Loaded {metric_name} (lower_better={metric_models[metric_name].lower_better})")
        except Exception as e:
            print(f"  Failed to load {metric_name}: {e}")

    to_tensor = transforms.ToTensor()
    results = []

    for item in tqdm(manifest, desc="Computing NR-IQA baselines"):
        enh_path = item['enhanced_path']
        if not os.path.exists(enh_path):
            continue

        try:
            img = Image.open(enh_path).convert('RGB')
            img_tensor = to_tensor(img).unsqueeze(0).to(device)
        except Exception as e:
            print(f"Error loading {enh_path}: {e}")
            continue

        scores = {
            'scene': item['scene'],
            'image': item['image'],
            'method': item['method'],
            'psnr_gt': item['psnr'],
            'enhanced_path': enh_path,
        }

        for metric_name, model in metric_models.items():
            try:
                with torch.no_grad():
                    score = model(img_tensor).item()
                scores[metric_name] = float(score)
            except Exception:
                scores[metric_name] = float('nan')

        results.append(scores)
        torch.cuda.empty_cache()

    return results


def analyze_results(results, metrics_list):
    """Correlation and selection metrics for each baseline, with scores oriented so that higher = better."""
    analysis = {}

    for metric_name in metrics_list:
        lower_better = lower_better_of(metric_name)
        sign = -1.0 if lower_better else 1.0
        valid = [r for r in results if metric_name in r and not np.isnan(r[metric_name])]
        if len(valid) < 3:
            continue

        preds = np.array([sign * r[metric_name] for r in valid])
        gts = np.array([r['psnr_gt'] for r in valid])
        plcc = float(np.corrcoef(preds, gts)[0, 1])
        srcc, _ = stats.spearmanr(preds, gts)

        # Selection metrics (per scene+image group)
        groups = defaultdict(list)
        for r, p in zip(valid, preds):
            groups[f"{r['scene']}_{r['image']}"].append({'pred': p, 'gt': r['psnr_gt']})

        top1_correct = 0
        top5_correct = 0
        regrets = []
        n_groups = 0

        for candidates in groups.values():
            if len(candidates) < 2:
                continue
            n_groups += 1

            sorted_pred = sorted(candidates, key=lambda x: x['pred'], reverse=True)
            oracle = max(c['gt'] for c in candidates)
            pred_best = sorted_pred[0]['gt']

            # Top-1 / top-5: a selection within 0.1 dB of the oracle counts as correct
            if abs(pred_best - oracle) < 0.1:
                top1_correct += 1
            if any(abs(c['gt'] - oracle) < 0.1 for c in sorted_pred[:5]):
                top5_correct += 1

            regrets.append(oracle - pred_best)

        analysis[metric_name] = {
            'lower_better': lower_better,
            'plcc': plcc,
            'srcc': float(srcc),
            'n_samples': len(preds),
            'top1_acc': float(top1_correct / max(n_groups, 1)),
            'top5_acc': float(top5_correct / max(n_groups, 1)),
            'mean_regret': float(np.mean(regrets)) if regrets else 0,
            'median_regret': float(np.median(regrets)) if regrets else 0,
            'n_groups': n_groups,
        }

    return analysis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, default=None,
                        help='test manifest; required unless --scores is given')
    parser.add_argument('--scores', type=str, default=None,
                        help='existing baseline_scores.json to re-analyze (no scoring)')
    parser.add_argument('--output_dir', type=str, default='results/baselines')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--metrics', type=str, nargs='+', default=PAPER_METRICS)
    args = parser.parse_args()
    if not args.manifest and not args.scores:
        parser.error('give --manifest (compute scores) or --scores (re-analyze)')

    os.makedirs(args.output_dir, exist_ok=True)

    if args.scores:
        with open(args.scores, 'r') as f:
            results = json.load(f)
        metrics = [m for m in args.metrics if any(m in r for r in results)]
        print(f"Re-analyzing {len(results)} samples from {args.scores}: {metrics}")
    else:
        with open(args.manifest, 'r') as f:
            manifest = json.load(f)
        metrics = args.metrics
        print(f"Evaluating {len(manifest)} samples with baselines: {metrics}")
        results = compute_nr_iqa_scores(manifest, metrics, torch.device(args.device))

        # Save raw scores (as returned by pyiqa, not oriented)
        scores_path = os.path.join(args.output_dir, 'baseline_scores.json')
        with open(scores_path, 'w') as f:
            json.dump(results, f, indent=2)

    # Analyze
    analysis = analyze_results(results, metrics)

    # Print
    print(f"\n{'='*88}")
    print(f"{'Metric':<15} {'Lower-better':>12} {'PLCC':>8} {'SRCC':>8} {'Top-1':>8} {'Top-5':>8} {'Regret':>10} {'N':>6}")
    print(f"{'='*88}")
    for metric, m in sorted(analysis.items(), key=lambda x: -x[1]['srcc']):
        print(f"{metric:<15} {str(m['lower_better']):>12} {m['plcc']:>8.4f} {m['srcc']:>8.4f} "
              f"{m['top1_acc']:>7.2%} {m['top5_acc']:>7.2%} {m['mean_regret']:>9.3f}dB {m['n_samples']:>6}")
    print("Correlations use scores oriented so that higher = better (pyiqa lower_better).")

    # Save analysis
    analysis_path = os.path.join(args.output_dir, 'baseline_analysis.json')
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nResults saved to {args.output_dir}")


if __name__ == '__main__':
    main()

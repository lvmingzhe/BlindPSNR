"""Evaluate NR-IQA baselines (NIQE, BRISQUE, MUSIQ, etc.) on test set.

Uses pyiqa library for all metric computation.

Usage:
    python scripts/eval_baselines.py \
        --manifest data/generated/test.json \
        --output_dir results/baselines
"""

import os
import sys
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


def compute_nr_iqa_scores(manifest, metrics_list, device, batch_size=1):
    """Compute NR-IQA scores for all enhanced images."""
    # Load metric models
    metric_models = {}
    for metric_name in metrics_list:
        try:
            metric_models[metric_name] = pyiqa.create_metric(
                metric_name, device=device
            )
            print(f"  Loaded {metric_name}")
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
            except Exception as e:
                scores[metric_name] = float('nan')

        results.append(scores)
        torch.cuda.empty_cache()

    return results


def analyze_results(results, metrics_list):
    """Compute correlation and selection metrics for each baseline."""
    analysis = {}

    for metric_name in metrics_list:
        preds = []
        gts = []
        for r in results:
            if metric_name in r and not np.isnan(r[metric_name]):
                preds.append(r[metric_name])
                gts.append(r['psnr_gt'])

        if len(preds) < 3:
            continue

        preds = np.array(preds)
        gts = np.array(gts)

        plcc = float(np.corrcoef(preds, gts)[0, 1])
        srcc, _ = stats.spearmanr(preds, gts)

        # Check if metric is lower-is-better
        if plcc < 0:
            preds_for_selection = -preds  # Flip for selection
        else:
            preds_for_selection = preds

        # Selection metrics (per scene+image group)
        groups = defaultdict(list)
        for r in results:
            if metric_name in r and not np.isnan(r[metric_name]):
                key = f"{r['scene']}_{r['image']}"
                score = r[metric_name] if plcc > 0 else -r[metric_name]
                groups[key].append({'pred': score, 'gt': r['psnr_gt']})

        top1_correct = 0
        top5_correct = 0
        regrets = []
        n_groups = 0

        for key, candidates in groups.items():
            if len(candidates) < 2:
                continue
            n_groups += 1

            sorted_pred = sorted(candidates, key=lambda x: x['pred'], reverse=True)
            sorted_gt = sorted(candidates, key=lambda x: x['gt'], reverse=True)
            oracle = sorted_gt[0]['gt']
            pred_best = sorted_pred[0]['gt']

            if abs(pred_best - oracle) < 0.1:
                top1_correct += 1

            # Top-5: is the GT best in top-5 predictions?
            top5_gts = {c['gt'] for c in sorted_pred[:5]}
            if oracle in top5_gts or any(abs(g - oracle) < 0.1 for g in top5_gts):
                top5_correct += 1

            regrets.append(oracle - pred_best)

        analysis[metric_name] = {
            'plcc': float(plcc),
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
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='results/baselines')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--metrics', type=str, nargs='+',
                        default=['niqe', 'brisque', 'musiq', 'maniqa',
                                 'topiq_nr', 'clipiqa', 'nima'])
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.manifest, 'r') as f:
        manifest = json.load(f)
    print(f"Evaluating {len(manifest)} samples with baselines: {args.metrics}")

    # Compute scores
    results = compute_nr_iqa_scores(manifest, args.metrics, device)

    # Save raw scores
    scores_path = os.path.join(args.output_dir, 'baseline_scores.json')
    with open(scores_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Analyze
    analysis = analyze_results(results, args.metrics)

    # Print
    print(f"\n{'='*80}")
    print(f"{'Metric':<15} {'PLCC':>8} {'SRCC':>8} {'Top-1':>8} {'Top-5':>8} {'Regret':>10} {'N':>6}")
    print(f"{'='*80}")
    for metric, m in sorted(analysis.items(), key=lambda x: -abs(x[1]['srcc'])):
        print(f"{metric:<15} {m['plcc']:>8.4f} {m['srcc']:>8.4f} "
              f"{m['top1_acc']:>7.2%} {m['top5_acc']:>7.2%} {m['mean_regret']:>9.3f}dB {m['n_samples']:>6}")

    # Save analysis
    analysis_path = os.path.join(args.output_dir, 'baseline_analysis.json')
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nResults saved to {args.output_dir}")


if __name__ == '__main__':
    main()

"""Evaluate NR-IQA baselines on a test manifest.

Uses the pyiqa library for all metric computation.

Usage:
    python scripts/eval_baselines.py \
        --manifest data/test.json \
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='results/baselines')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--metrics', type=str, nargs='+',
                        default=['niqe', 'brisque', 'piqe', 'musiq',
                                 'maniqa', 'hyperiqa', 'topiq_nr'])
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.manifest, 'r') as f:
        manifest = json.load(f)
    print(f"Evaluating {len(manifest)} samples with: {args.metrics}")

    metric_models = {}
    for name in args.metrics:
        try:
            metric_models[name] = pyiqa.create_metric(name, device=device)
        except Exception as e:
            print(f"  Failed to load {name}: {e}")

    to_tensor = transforms.ToTensor()
    results = []

    for item in tqdm(manifest, desc="Computing baselines"):
        img = to_tensor(Image.open(item['enhanced_path']).convert('RGB'))
        img = img.unsqueeze(0).to(device)

        scores = {'scene': item['scene'], 'image': item['image'],
                  'method': item['method'], 'psnr_gt': item['psnr']}
        for name, model in metric_models.items():
            try:
                with torch.no_grad():
                    scores[name] = float(model(img).item())
            except Exception:
                scores[name] = float('nan')
        results.append(scores)
        torch.cuda.empty_cache()

    for name in metric_models:
        preds = [r[name] for r in results if not np.isnan(r.get(name, float('nan')))]
        gts = [r['psnr_gt'] for r in results if not np.isnan(r.get(name, float('nan')))]
        if len(preds) < 3:
            continue
        preds, gts = np.array(preds), np.array(gts)
        plcc = float(np.corrcoef(preds, gts)[0, 1])
        srcc, _ = stats.spearmanr(preds, gts)
        print(f"  {name:<12}  PLCC={plcc:+.4f}  SRCC={float(srcc):+.4f}")

    with open(os.path.join(args.output_dir, 'baseline_scores.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.output_dir}")


if __name__ == '__main__':
    main()

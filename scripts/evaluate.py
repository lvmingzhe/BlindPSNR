"""Evaluate BlindPSNR: compute PLCC, SRCC, RMSE, Top-1, Top-5, Regret.

Usage:
    python scripts/evaluate.py \
        --manifest data/test.json \
        --model_ckpt checkpoints/best_student.pth \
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


def evaluate_model(model, data_loader, device, is_teacher=False):
    model.eval()
    all_preds, all_gts = [], []
    all_scenes, all_images, all_methods = [], [], []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            enhanced = batch['enhanced'].to(device)
            low = batch['low'].to(device)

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


def compute_metrics(results):
    psnr_pred = results['psnr_pred']
    psnr_gt = results['psnr_gt']

    plcc = float(np.corrcoef(psnr_pred, psnr_gt)[0, 1])
    srcc, _ = stats.spearmanr(psnr_pred, psnr_gt)
    rmse = float(np.sqrt(np.mean((psnr_pred - psnr_gt) ** 2)))

    groups = defaultdict(list)
    for i in range(len(psnr_pred)):
        key = f"{results['scenes'][i]}_{results['images'][i]}"
        groups[key].append({'pred': psnr_pred[i], 'gt': psnr_gt[i]})

    top1_correct, top5_correct, regrets, n_groups = 0, 0, [], 0
    for candidates in groups.values():
        if len(candidates) < 2:
            continue
        n_groups += 1
        sorted_pred = sorted(candidates, key=lambda x: x['pred'], reverse=True)
        sorted_gt = sorted(candidates, key=lambda x: x['gt'], reverse=True)
        oracle = sorted_gt[0]['gt']
        pred_best = sorted_pred[0]['gt']

        if abs(pred_best - oracle) < 0.1:
            top1_correct += 1
        top5_gts = {c['gt'] for c in sorted_pred[:5]}
        if oracle in top5_gts or any(abs(g - oracle) < 0.1 for g in top5_gts):
            top5_correct += 1
        regrets.append(oracle - pred_best)

    regrets = np.array(regrets)
    return {
        'plcc': plcc, 'srcc': float(srcc), 'rmse': rmse,
        'top1_acc': top1_correct / max(n_groups, 1),
        'top5_acc': top5_correct / max(n_groups, 1),
        'mean_regret': float(np.mean(regrets)),
        'n_groups': n_groups,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--model_ckpt', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='results/eval')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--is_teacher', action='store_true')
    parser.add_argument('--teacher_mode', type=str, default='learned',
                        choices=['learned', 'analytic'])
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.is_teacher and args.teacher_mode == 'analytic':
        model = AnalyticTeacher().to(device)
    else:
        model = DLESModel(is_teacher=args.is_teacher, pretrained=False).to(device)
        model.load_state_dict(torch.load(args.model_ckpt, map_location=device))
    model.eval()

    dataset = NRPSNRDataset(args.manifest, crop_size=512, mode='val',
                            return_dense_target=False, pair_sampling=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    results = evaluate_model(model, loader, device, is_teacher=args.is_teacher)
    metrics = compute_metrics(results)

    print(f"\nPLCC: {metrics['plcc']:.4f}  SRCC: {metrics['srcc']:.4f}  "
          f"RMSE: {metrics['rmse']:.2f} dB")
    print(f"Top-1: {metrics['top1_acc']:.2%}  Top-5: {metrics['top5_acc']:.2%}  "
          f"Regret: {metrics['mean_regret']:.3f} dB  ({metrics['n_groups']} groups)")

    report = {'metrics': metrics, 'model': args.model_ckpt, 'manifest': args.manifest}
    with open(os.path.join(args.output_dir, 'evaluation_report.json'), 'w') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main()

"""Train the BlindPSNR student model.

Usage:
    python scripts/train_student.py \
        --train_manifest data/train.json \
        --val_manifest data/val.json \
        --output_dir checkpoints/student
"""

import os
import sys
import json
import argparse
import random
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import DLESModel
from src.analytic_teacher import AnalyticTeacher
from src.dataset import NRPSNRDataset, SceneGroupSampler
from src.losses import StudentLoss


PSNR_FACTOR = -4.34294


def generate_rank_pairs(scenes, images, methods, psnrs, min_gap=0.2,
                        cross_method_boost=1.5):
    group_indices = {}
    for i, (scene, image) in enumerate(zip(scenes, images)):
        key = f"{scene}_{image}"
        if key not in group_indices:
            group_indices[key] = []
        group_indices[key].append(i)

    idx_i_list, idx_j_list, labels, weights, gaps = [], [], [], [], []

    for indices in group_indices.values():
        if len(indices) < 2:
            continue
        for ia in range(len(indices) - 1):
            for ib in range(ia + 1, len(indices)):
                a, b = indices[ia], indices[ib]
                gap = abs(psnrs[a] - psnrs[b])
                if gap < min_gap:
                    continue
                label = 1.0 if psnrs[a] > psnrs[b] else -1.0
                weight = min(gap / 2.0, 1.0)
                if methods[a] != methods[b]:
                    weight *= cross_method_boost
                idx_i_list.append(a)
                idx_j_list.append(b)
                labels.append(label)
                weights.append(min(weight, 2.0))
                gaps.append(gap)

    if not labels:
        empty = torch.tensor([], dtype=torch.float32)
        return {'idx_i': torch.tensor([], dtype=torch.long),
                'idx_j': torch.tensor([], dtype=torch.long),
                'labels': empty, 'weights': empty, 'gaps': empty}

    return {
        'idx_i': torch.tensor(idx_i_list, dtype=torch.long),
        'idx_j': torch.tensor(idx_j_list, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.float32),
        'weights': torch.tensor(weights, dtype=torch.float32),
        'gaps': torch.tensor(gaps, dtype=torch.float32),
    }


def generate_group_targets(scenes, images, psnrs):
    group_indices = defaultdict(list)
    for i, (scene, image) in enumerate(zip(scenes, images)):
        group_indices[f"{scene}_{image}"].append(i)

    indices, group_psnrs = [], []
    for members in group_indices.values():
        if len(members) < 2:
            continue
        indices.append(torch.tensor(members, dtype=torch.long))
        group_psnrs.append(torch.tensor([psnrs[idx] for idx in members], dtype=torch.float32))

    return {'indices': indices, 'psnr': group_psnrs}


def validate(model, val_loader, device):
    model.eval()
    psnr_preds, psnr_gts, scenes, images = [], [], [], []

    with torch.no_grad():
        for batch in val_loader:
            enhanced = batch['enhanced'].to(device)
            low = batch['low'].to(device)
            pred = model(enhanced, low)
            psnr_preds.extend((PSNR_FACTOR * pred['log_mse'].cpu()).numpy().tolist())
            psnr_gts.extend(batch['psnr'].numpy().tolist())
            scenes.extend(batch['scene'])
            images.extend(batch['image'])

    psnr_preds = np.array(psnr_preds)
    psnr_gts = np.array(psnr_gts)
    srcc, _ = stats.spearmanr(psnr_preds, psnr_gts)

    groups = defaultdict(list)
    for i in range(len(psnr_preds)):
        groups[f"{scenes[i]}_{images[i]}"].append({'pred': psnr_preds[i], 'gt': psnr_gts[i]})

    regrets = []
    for candidates in groups.values():
        if len(candidates) < 2:
            continue
        oracle = max(c['gt'] for c in candidates)
        pred_best = max(candidates, key=lambda x: x['pred'])['gt']
        regrets.append(oracle - pred_best)

    model.train()
    return {
        'srcc': float(srcc) if not np.isnan(srcc) else 0.0,
        'mean_regret': float(np.mean(regrets)) if regrets else float('inf'),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_manifest', type=str, required=True)
    parser.add_argument('--val_manifest', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='checkpoints/student')
    parser.add_argument('--crop_size', type=int, default=384)
    parser.add_argument('--scenes_per_batch', type=int, default=4)
    parser.add_argument('--candidates_per_scene', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    train_dataset = NRPSNRDataset(
        args.train_manifest, crop_size=args.crop_size, mode='train',
        return_dense_target=True, pair_sampling=False)
    val_dataset = NRPSNRDataset(
        args.val_manifest, crop_size=args.crop_size, mode='val',
        return_dense_target=True, pair_sampling=False)

    train_sampler = SceneGroupSampler(
        train_dataset, scenes_per_batch=args.scenes_per_batch,
        candidates_per_scene=args.candidates_per_scene)
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=args.scenes_per_batch * args.candidates_per_scene,
        shuffle=False, num_workers=args.num_workers, pin_memory=True)

    batch_size = args.scenes_per_batch * args.candidates_per_scene
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
    print(f"Batch: {args.scenes_per_batch} scenes x {args.candidates_per_scene} "
          f"candidates = {batch_size}")

    student = DLESModel(is_teacher=False, pretrained=True).to(device)
    teacher = AnalyticTeacher().to(device)
    teacher.eval()

    criterion = StudentLoss(
        w_reg=1.0, w_gdist=0.5, w_dgt=0.75, w_ddist=0.5,
        w_cons=0.2, w_rank=0.25, w_topk=0.3,
        topk_k=3, topk_margin=1.0)

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()

    best_srcc = -float('inf')
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        student.train()
        epoch_loss = 0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            enhanced = batch['enhanced'].to(device)
            low = batch['low'].to(device)
            gt = batch['gt'].to(device)
            log_mse_gt = batch['log_mse'].to(device)
            dense_target = batch['dense_target'].to(device)
            scenes_b = batch['scene']
            images_b = batch['image']
            methods_b = batch['method']
            psnrs_b = batch['psnr'].numpy().tolist()

            with autocast():
                pred = student(enhanced, low)
                target = {'dense_target': dense_target, 'log_mse': log_mse_gt}

                with torch.no_grad():
                    teacher_pred = teacher(enhanced, gt)

                rank_pairs = generate_rank_pairs(scenes_b, images_b, methods_b, psnrs_b)
                rank_pairs = {k: v.to(device) for k, v in rank_pairs.items()}
                group_targets = generate_group_targets(scenes_b, images_b, psnrs_b)
                group_targets = {
                    'indices': [x.to(device) for x in group_targets['indices']],
                    'psnr': [x.to(device) for x in group_targets['psnr']],
                }

                losses = criterion(pred, target, teacher_pred, rank_pairs, group_targets)
                loss = losses['total']

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({'loss': f"{loss.item():.4f}",
                              'lr': f"{scheduler.get_last_lr()[0]:.6f}"})

        val_metrics = validate(student, val_loader, device)

        print(f"Epoch {epoch}: loss={epoch_loss/max(n_batches,1):.4f}, "
              f"SRCC={val_metrics['srcc']:.4f}, Regret={val_metrics['mean_regret']:.3f}")

        if val_metrics['srcc'] > best_srcc:
            best_srcc = val_metrics['srcc']
            best_epoch = epoch
            torch.save(student.state_dict(),
                       os.path.join(args.output_dir, 'best_student.pth'))
            print(f"  New best SRCC: {best_srcc:.4f}")

    torch.save(student.state_dict(),
               os.path.join(args.output_dir, 'final_student.pth'))
    print(f"\nDone. Best epoch={best_epoch}, SRCC={best_srcc:.4f}")


if __name__ == '__main__':
    main()

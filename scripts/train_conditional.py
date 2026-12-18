"""Train the brightness-conditioned BlindPSNR v2.0 predictor (IEEE SPL revision).

Reproduces the exact 30-epoch recipe of Sec. II-B--II-C and Supplementary Sec. II:
  - Input: (L, E) with pre-backbone channel-mean recentering on E (E <- E - mu_E + 0.45)
  - Shared ConvNeXt-Tiny backbone in two 3-channel forward passes + windowed cross-attention
  - Objective: L = L_reg(s_bar) + 0.5 * L_gdist(s_c) + 0.25 * L_rank
      * L_reg   uses precomputed full-image log content error s_bar = ln max(R, 1e-6)
      * L_gdist uses crop-level log content error s_c on the 384x384 crop (8 px border)
      * L_rank  uses pairwise logistic + smooth-L1 gap regression (beta = 0.25)
  - Evaluated at the last epoch (no validation early stopping); seeds 42, 123, 456.

Usage:
    python scripts/train_conditional.py \
        --config configs/blindpsnr_r1.json \
        --dataset_root /path/to/datasets \
        --seed 42 \
        --output_dir checkpoints/blindpsnr_r1_s42
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analytic_teacher import AnalyticTeacher
from src.brightness import crop_log_r
from src.dataset import ContentErrorDataset, SceneGroupSampler
from src.losses import StudentLoss
from src.model import build_blindpsnr
from scripts.train_student import generate_group_targets, generate_rank_pairs


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser(description='Train BlindPSNR v2.0 (brightness-conditioned)')
    ap.add_argument('--config', type=str, default='configs/blindpsnr_r1.json')
    ap.add_argument('--train_manifest', type=str, default=None)
    ap.add_argument('--train_stats', type=str, default=None)
    ap.add_argument('--dataset_root', type=str, default=None,
                    help='Replaces {DATASET_ROOT} placeholder in sanitized manifests')
    ap.add_argument('--output_dir', type=str, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--no_pretrained', action='store_true')
    ap.add_argument('--max_steps', type=int, default=0,
                    help='If > 0, stop after this many steps (smoke test, no final checkpoint)')
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    manifest_path = args.train_manifest or cfg['train_manifest']
    stats_path = args.train_stats or cfg['train_stats']
    epochs = args.epochs if args.epochs is not None else int(cfg['epochs'])

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    with np.load(stats_path) as z:
        stats = {k: z[k].copy() for k in z.files}

    ds = ContentErrorDataset(
        manifest_path,
        crop_size=int(cfg['crop_size']),
        mode='train',
        return_dense_target=True,
        recompute_train_targets=bool(cfg.get('recompute_train_targets', False)),
        dataset_root=args.dataset_root,
        stats=stats,
        eps=float(cfg.get('eps', 1e-6)),
    )
    sampler = SceneGroupSampler(
        ds,
        scenes_per_batch=int(cfg['scenes_per_batch']),
        candidates_per_scene=int(cfg['candidates_per_scene']),
        balance_methods=bool(cfg.get('balance_methods', True)),
        balance_domains=False,
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
    )

    student = build_blindpsnr(
        pretrained=(bool(cfg.get('pretrained_backbone', True)) and not args.no_pretrained),
        fusion_mode=cfg.get('fusion_mode', 'cross_attn'),
        brightness_conditioned=bool(cfg.get('brightness_conditioned', True)),
        input_norm_mode=cfg.get('input_norm_mode', 'offset'),
        m0=float(cfg.get('input_norm_m0', 0.45)),
    ).to(device)
    teacher = AnalyticTeacher().to(device).eval()
    criterion = StudentLoss(**cfg['loss'])
    opt = torch.optim.AdamW(
        student.parameters(),
        lr=float(cfg['lr']),
        weight_decay=float(cfg['weight_decay']),
    )

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    warm_steps = int(cfg.get('warmup_epochs', 3)) * steps_per_epoch

    def lr_lambda(step):
        if warm_steps > 0 and step < warm_steps:
            return step / warm_steps
        return 0.5 * (1.0 + np.cos(np.pi * (step - warm_steps) / max(total_steps - warm_steps, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = GradScaler(enabled=(device.type == 'cuda'))

    rank_cfg = cfg.get('rank_pairs', {})
    min_gap = float(rank_cfg.get('min_gap', 0.2))
    cross_boost = float(rank_cfg.get('cross_method_boost', 1.5))
    border = int(cfg.get('border_crop', 8))
    eps = float(cfg.get('eps', 1e-6))

    run_cfg = dict(
        cfg,
        seed=args.seed,
        epochs=epochs,
        train_manifest=str(manifest_path),
        train_stats=str(stats_path),
        steps_per_epoch=steps_per_epoch,
        n_train=len(ds),
    )
    (out / 'config.json').write_text(json.dumps(run_cfg, indent=2) + '\n', encoding='utf-8')

    history = []
    for epoch in range(1, epochs + 1):
        student.train()
        t0, sums, n = time.time(), {}, 0
        for batch in loader:
            enhanced = batch['enhanced'].to(device, non_blocking=True)
            low = batch['low'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)
            dense_target = batch['dense_target'].to(device, non_blocking=True)
            log_target = batch['r_target'].to(device, non_blocking=True)
            scenes, images, methods, domains = (
                batch['scene'], batch['image'], batch['method'], batch['domain']
            )
            rho = batch['rho'].numpy().tolist()

            with torch.no_grad():
                distill_target = crop_log_r(enhanced.float(), gt.float(), border=border, eps=eps)

            with autocast(enabled=(device.type == 'cuda')):
                pred = student(enhanced, low)
                target = {'dense_target': dense_target, 'log_mse': log_target}
                with torch.no_grad():
                    tp = dict(teacher(enhanced, gt))
                tp['log_mse'] = distill_target
                rank_pairs = {
                    k: v.to(device)
                    for k, v in generate_rank_pairs(
                        scenes, images, methods, rho,
                        min_gap=min_gap, cross_method_boost=cross_boost,
                    ).items()
                }
                gtg = generate_group_targets(scenes, images, rho)
                gtg = {
                    'indices': [x.to(device) for x in gtg['indices']],
                    'psnr': [x.to(device) for x in gtg['psnr']],
                }
                losses = criterion(pred, target, tp, rank_pairs, gtg, methods=methods, domains=domains)
                loss = losses['total']

            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch} step {n}')

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), float(cfg.get('grad_clip', 1.0)))
            scaler.step(opt)
            scaler.update()
            sched.step()

            n += 1
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.item())

            if n % 200 == 0 or (args.max_steps and n >= args.max_steps):
                el = time.time() - t0
                print(
                    f'epoch {epoch}/{epochs} step {n}/{steps_per_epoch} '
                    f'loss={loss.item():.4f} reg={losses["reg"].item():.4f} '
                    f'gdist={losses["gdist"].item():.4f} rank={losses["rank"].item():.4f} '
                    f'({el:.1f}s)',
                    flush=True,
                )
            if args.max_steps and n >= args.max_steps:
                print(f'Smoke test completed ({n} steps).')
                return

        rec = dict(
            epoch=epoch,
            seconds=time.time() - t0,
            lr=sched.get_last_lr()[0],
            **{k: v / max(n, 1) for k, v in sums.items()},
        )
        history.append(rec)
        print(json.dumps(rec), flush=True)
        (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')

    torch.save(student.state_dict(), out / 'final_state_dict.pth')
    print(f'Saved last-epoch checkpoint to {out / "final_state_dict.pth"}')


if __name__ == '__main__':
    main()

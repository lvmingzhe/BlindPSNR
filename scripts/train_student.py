"""Train the NR student model for DLES-NRPSNR.

Student sees (low_light, enhanced) pairs and learns via:
- GT supervision (dense + global log-MSE)
- Teacher distillation (dense + global)
- Same-scene pairwise ranking
- Confidence estimation

Usage:
    python scripts/train_student.py \
        --train_manifest data/generated/train.json \
        --val_manifest data/generated/val.json \
        --teacher_ckpt checkpoints/teacher/best_teacher.pth \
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
                        cross_method_boost=1.5, min_cross_method_ratio=0.0):
    """Generate all valid ranking pairs within the same scene+image group.

    If min_cross_method_ratio > 0, ensures at least that fraction of pairs
    are cross-method by upsampling cross-method pairs.
    """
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
                a = indices[ia]
                b = indices[ib]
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

    if len(labels) == 0:
        return {
            'idx_i': torch.tensor([], dtype=torch.long),
            'idx_j': torch.tensor([], dtype=torch.long),
            'labels': torch.tensor([], dtype=torch.float32),
            'weights': torch.tensor([], dtype=torch.float32),
            'gaps': torch.tensor([], dtype=torch.float32),
        }

    # Enforce minimum cross-method pair ratio by upsampling
    if min_cross_method_ratio > 0 and len(labels) > 0:
        cross_mask = [methods[idx_i_list[k]] != methods[idx_j_list[k]]
                      for k in range(len(labels))]
        n_cross = sum(cross_mask)
        n_total = len(labels)
        current_ratio = n_cross / n_total if n_total > 0 else 0

        if current_ratio < min_cross_method_ratio and n_cross > 0:
            # Need to upsample cross-method pairs
            target_cross = int(min_cross_method_ratio * n_total / (1 - min_cross_method_ratio))
            target_cross = max(target_cross, n_cross)
            cross_indices = [k for k, m in enumerate(cross_mask) if m]
            n_extra = target_cross - n_cross
            if n_extra > 0:
                extra = [cross_indices[k % len(cross_indices)] for k in range(n_extra)]
                for k in extra:
                    idx_i_list.append(idx_i_list[k])
                    idx_j_list.append(idx_j_list[k])
                    labels.append(labels[k])
                    weights.append(weights[k])
                    gaps.append(gaps[k])

    return {
        'idx_i': torch.tensor(idx_i_list, dtype=torch.long),
        'idx_j': torch.tensor(idx_j_list, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.float32),
        'weights': torch.tensor(weights, dtype=torch.float32),
        'gaps': torch.tensor(gaps, dtype=torch.float32),
    }


def generate_group_targets(scenes, images, psnrs):
    """Generate per-group candidate indices for listwise selection loss."""
    group_indices = defaultdict(list)
    for i, (scene, image) in enumerate(zip(scenes, images)):
        group_indices[f"{scene}_{image}"].append(i)

    indices = []
    group_psnrs = []
    for members in group_indices.values():
        if len(members) < 2:
            continue
        indices.append(torch.tensor(members, dtype=torch.long))
        group_psnrs.append(torch.tensor([psnrs[idx] for idx in members], dtype=torch.float32))

    return {
        'indices': indices,
        'psnr': group_psnrs,
    }


def precompute_teacher_outputs(teacher, dataset, device, batch_size=8, num_workers=4):
    """Precompute teacher dense maps and log-MSE for all training data."""
    teacher.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    all_dense = []
    all_logmse = []

    print("Precomputing teacher outputs...")
    with torch.no_grad():
        for batch in tqdm(loader):
            enhanced = batch['enhanced'].to(device)
            gt = batch['gt'].to(device)
            pred = teacher(enhanced, gt)
            all_dense.append(pred['dense_map'].cpu())
            all_logmse.append(pred['log_mse'].cpu())

    return torch.cat(all_dense, dim=0), torch.cat(all_logmse, dim=0)


def compute_global_metrics(psnr_pred, psnr_gt):
    if len(psnr_pred) < 2:
        return {'plcc': 0.0, 'srcc': 0.0, 'rmse': 0.0}

    plcc = np.corrcoef(psnr_pred, psnr_gt)[0, 1]
    srcc, _ = stats.spearmanr(psnr_pred, psnr_gt)
    rmse = np.sqrt(np.mean((psnr_pred - psnr_gt) ** 2))

    if np.isnan(plcc):
        plcc = 0.0
    if np.isnan(srcc):
        srcc = 0.0

    return {
        'plcc': float(plcc),
        'srcc': float(srcc),
        'rmse': float(rmse),
    }


def compute_selection_metrics(results):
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

    for candidates in groups.values():
        if len(candidates) < 2:
            continue
        n_groups += 1

        sorted_pred = sorted(candidates, key=lambda x: x['pred'], reverse=True)
        sorted_gt = sorted(candidates, key=lambda x: x['gt'], reverse=True)

        oracle_psnr = sorted_gt[0]['gt']
        pred_best_gt = sorted_pred[0]['gt']

        if abs(pred_best_gt - oracle_psnr) < 0.1:
            top1_correct += 1

        top5_gts = {c['gt'] for c in sorted_pred[:5]}
        if oracle_psnr in top5_gts or any(abs(g - oracle_psnr) < 0.1 for g in top5_gts):
            top5_correct += 1

        regrets.append(oracle_psnr - pred_best_gt)

    if n_groups == 0:
        return {
            'top1_acc': 0.0,
            'top5_acc': 0.0,
            'mean_regret': float('inf'),
            'median_regret': float('inf'),
            'max_regret': float('inf'),
            'n_groups': 0,
        }

    regrets = np.array(regrets, dtype=np.float32)
    return {
        'top1_acc': float(top1_correct / n_groups),
        'top5_acc': float(top5_correct / n_groups),
        'mean_regret': float(np.mean(regrets)),
        'median_regret': float(np.median(regrets)),
        'max_regret': float(np.max(regrets)),
        'n_groups': int(n_groups),
    }


def selection_score(metrics, selection_metric):
    metric_map = {
        'srcc': metrics['srcc'],
        'plcc': metrics['plcc'],
        'neg_rmse': -metrics['rmse'],
        'neg_regret': -metrics['mean_regret'],
        'neg_median_regret': -metrics['median_regret'],
        'top1': metrics['top1_acc'],
        'top5': metrics['top5_acc'],
    }
    if selection_metric == 'composite':
        # Composite is computed externally (needs two val sets); validate()
        # returns srcc/neg_regret per partition and the train loop combines them.
        return float(metric_map['srcc'])
    if selection_metric == 'srcc_top1':
        return float(0.5 * metrics['srcc'] + 0.5 * metrics['top1_acc'])
    if selection_metric not in metric_map:
        raise ValueError(f'Unsupported selection metric: {selection_metric}')
    return float(metric_map[selection_metric])


def validate(model, val_loader, criterion, device, selection_metric, no_lowlight_input=False):
    model.eval()
    total_loss = 0
    psnr_preds = []
    psnr_gts = []
    scenes = []
    images = []
    methods = []

    with torch.no_grad():
        for batch in val_loader:
            enhanced = batch['enhanced'].to(device)
            low = enhanced if no_lowlight_input else batch['low'].to(device)
            log_mse_gt = batch['log_mse'].to(device)
            dense_target = batch['dense_target'].to(device)

            pred = model(enhanced, low)
            target = {'dense_target': dense_target, 'log_mse': log_mse_gt}
            losses = criterion(pred, target, teacher_pred=None, rank_pairs=None, group_targets=None)
            total_loss += losses['total'].item()

            psnr_pred = PSNR_FACTOR * pred['log_mse'].cpu().numpy()
            psnr_gt = batch['psnr'].numpy()
            psnr_preds.extend(psnr_pred.tolist())
            psnr_gts.extend(psnr_gt.tolist())
            scenes.extend(batch['scene'])
            images.extend(batch['image'])
            methods.extend(batch['method'])

    avg_loss = total_loss / len(val_loader)
    psnr_preds = np.array(psnr_preds)
    psnr_gts = np.array(psnr_gts)
    global_metrics = compute_global_metrics(psnr_preds, psnr_gts)
    selection_metrics = compute_selection_metrics({
        'psnr_pred': psnr_preds,
        'psnr_gt': psnr_gts,
        'scenes': scenes,
        'images': images,
        'methods': methods,
    })
    metrics = {
        'val_loss': float(avg_loss),
        **global_metrics,
        **selection_metrics,
    }
    metrics['selection_metric'] = selection_metric
    metrics['selection_score'] = selection_score(metrics, selection_metric)

    model.train()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_manifest', type=str, required=True)
    parser.add_argument('--val_manifest', type=str, required=True)
    parser.add_argument('--teacher_ckpt', type=str, default='')
    parser.add_argument('--init_ckpt', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='checkpoints/student')
    parser.add_argument('--resume_ckpt', type=str, default='',
                        help='Resume from a full training checkpoint saved by this script.')
    parser.add_argument('--auto_resume', action='store_true',
                        help='Resume from output_dir/latest_checkpoint.pth when it exists.')
    parser.add_argument('--teacher_mode', type=str, default='analytic', choices=['analytic', 'learned', 'none'])
    parser.add_argument('--crop_size', type=int, default=384)
    parser.add_argument('--scenes_per_batch', type=int, default=4)
    parser.add_argument('--candidates_per_scene', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--use_teacher_distill', dest='use_teacher_distill', action='store_true')
    parser.add_argument('--no_teacher_distill', dest='use_teacher_distill', action='store_false')
    parser.add_argument('--recompute_train_targets', action='store_true')
    parser.add_argument('--balance_methods', action='store_true')
    parser.add_argument('--balance_domains', action='store_true',
                        help='Interleave scene groups from different manifest domains.')
    parser.add_argument('--domain_weights', type=str, default='',
                        help='Weighted domain sampling, e.g. "lomo:25,lol:45,lsrw:25,mip360:5". '
                             'Requires --balance_domains.')
    parser.add_argument('--rank_cross_method_boost', type=float, default=1.5)
    parser.add_argument('--rank_gap_weight', type=float, default=0.25)
    parser.add_argument('--w_listwise', type=float, default=0.0)
    parser.add_argument('--listwise_temp', type=float, default=0.5)
    parser.add_argument('--w_topk', type=float, default=0.0)
    parser.add_argument('--topk_k', type=int, default=3)
    parser.add_argument('--topk_margin', type=float, default=1.0)
    parser.add_argument('--rank_margin', type=float, default=0.0)
    parser.add_argument('--min_cross_method_ratio', type=float, default=0.0)
    parser.add_argument('--low_brightness_jitter', type=float, default=0.0,
                        help='Log-uniform brightness jitter factor for low image. '
                             'E.g. 30.0 means scale by [1/30, 30]. 0=disabled.')
    parser.add_argument('--synth_distribution_aug', type=float, default=0.0,
                        help='Probability of synthetic distribution-shift augmentation '
                             'on enhanced images (0=disabled, 0.15=recommended).')
    parser.add_argument('--synth_aug_percentile_bias', type=float, default=0.34,
                        help='Weight for MSR-like percentile normalization in synth aug '
                             'type selection (rest split between histeq and channel_norm).')
    parser.add_argument('--synth_aug_curriculum', action='store_true',
                        help='Linearly ramp synth_distribution_aug from 0 to its value '
                             'over the first 2/3 of training epochs.')
    parser.add_argument('--use_nr_quality_features', action='store_true')
    parser.add_argument('--use_error_aware_pool', action='store_true',
                        help='Use dense-error-map-guided spatial attention for global pooling.')
    parser.add_argument('--use_diff_branch', action='store_true',
                        help='Add lightweight |enhanced-low| difference encoder branch.')
    parser.add_argument('--use_input_norm', action='store_true',
                        help='Add learnable InstanceNorm2d before backbone for distribution robustness.')
    parser.add_argument('--w_feat', type=float, default=0.0,
                        help='FPN-level feature distillation loss weight (0=disabled).')
    parser.add_argument('--reg_loss_type', type=str, default='hetero',
                        choices=['hetero', 'smooth_l1', 'mse'],
                        help='Global log-MSE regression loss. v16 uses smooth_l1.')
    parser.add_argument('--w_conf', type=float, default=0.0,
                        help='Confidence calibration loss weight.')
    parser.add_argument('--w_dense_global', type=float, default=0.0,
                        help='Dense log-mean-exp to global log-MSE loss weight.')
    parser.add_argument('--w_group', type=float, default=0.0,
                        help='Group-centered PSNR calibration loss weight.')
    parser.add_argument('--w_method_bias', type=float, default=0.0,
                        help='Weight for method-bias alignment loss')
    parser.add_argument('--w_vrex', type=float, default=0.0,
                        help='Weight for cross-domain/method risk variance loss.')
    parser.add_argument('--w_best', type=float, default=0.0,
                        help='Best-vs-rest Top-1 soft-margin loss weight.')
    parser.add_argument('--best_margin', type=float, default=0.25,
                        help='PSNR margin in dB for best-vs-rest loss.')
    parser.add_argument('--selection_metric', type=str, default='srcc',
                        choices=['srcc', 'plcc', 'neg_rmse', 'neg_regret',
                                 'neg_median_regret', 'top1', 'top5',
                                 'srcc_top1', 'composite'])
    parser.add_argument('--val_manifest_extra', type=str, default='',
                        help='Optional second val manifest (e.g., mip360 val) for '
                             'multi-domain selection. When set with --selection_metric=composite, '
                             'best score = composite_w_main * srcc(main) + '
                             'composite_w_extra * neg_regret(extra).')
    parser.add_argument('--composite_w_main', type=float, default=0.5,
                        help='Composite selection weight for main val SRCC.')
    parser.add_argument('--composite_w_extra', type=float, default=0.5,
                        help='Composite selection weight for extra val neg_regret.')
    parser.add_argument('--no_lowlight_input', action='store_true',
                        help='Ablation: replace low-light input with enhanced (removes side info).')
    parser.add_argument('--fusion_mode', type=str, default='cross_attn',
                        choices=['cross_attn', 'early_concat', 'feat_diff',
                                 'feat_concat', 'siamese_pool', 'single'])
    parser.set_defaults(use_teacher_distill=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Data
    train_dataset = NRPSNRDataset(
        args.train_manifest, crop_size=args.crop_size, mode='train',
        return_dense_target=True, pair_sampling=False,
        recompute_train_targets=args.recompute_train_targets,
        low_brightness_jitter=args.low_brightness_jitter,
        synth_distribution_aug=args.synth_distribution_aug,
        synth_aug_percentile_bias=args.synth_aug_percentile_bias
    )
    val_dataset = NRPSNRDataset(
        args.val_manifest, crop_size=args.crop_size, mode='val',
        return_dense_target=True, pair_sampling=False
    )

    # Use scene-group sampler for training
    domain_weights = None
    if args.domain_weights:
        domain_weights = {}
        for pair in args.domain_weights.split(','):
            k, v = pair.split(':')
            domain_weights[k.strip()] = float(v.strip())
        print(f"Domain weights: {domain_weights}")
    train_sampler = SceneGroupSampler(
        train_dataset,
        scenes_per_batch=args.scenes_per_batch,
        candidates_per_scene=args.candidates_per_scene,
        balance_methods=args.balance_methods,
        balance_domains=args.balance_domains,
        domain_weights=domain_weights
    )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.scenes_per_batch * args.candidates_per_scene,
        shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    val_extra_loader = None
    if args.val_manifest_extra:
        val_extra_dataset = NRPSNRDataset(
            args.val_manifest_extra, crop_size=args.crop_size, mode='val',
            return_dense_target=True, pair_sampling=False
        )
        val_extra_loader = DataLoader(
            val_extra_dataset,
            batch_size=args.scenes_per_batch * args.candidates_per_scene,
            shuffle=False, num_workers=args.num_workers, pin_memory=True
        )
        print(f"Extra val ({args.val_manifest_extra}): {len(val_extra_dataset)} samples")

    batch_size = args.scenes_per_batch * args.candidates_per_scene
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
    print(f"Batch: {args.scenes_per_batch} scenes × {args.candidates_per_scene} candidates = {batch_size}")

    # Student model
    student = DLESModel(
        is_teacher=False, pretrained=True,
        use_nr_quality_features=args.use_nr_quality_features,
        use_error_aware_pool=args.use_error_aware_pool,
        use_diff_branch=args.use_diff_branch,
        use_input_norm=args.use_input_norm,
        fusion_mode=args.fusion_mode,
    ).to(device)
    if args.init_ckpt:
        state = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        if isinstance(state, dict) and 'state_dict' in state and isinstance(state['state_dict'], dict):
            state = state['state_dict']
        # Partial loading: only load keys with matching shapes
        model_sd = student.state_dict()
        loadable = {k: v for k, v in state.items() if k in model_sd and model_sd[k].shape == v.shape}
        skipped = [k for k in state if k not in loadable]
        model_sd.update(loadable)
        student.load_state_dict(model_sd)
        print(f"Student initialized from {args.init_ckpt} "
              f"({len(loadable)}/{len(state)} keys, skipped {len(skipped)})")
        if skipped:
            print(f"  Skipped keys: {skipped}")

    # Load teacher for distillation
    teacher = None
    if args.use_teacher_distill and args.teacher_mode != 'none':
        if args.teacher_mode == 'analytic':
            teacher = AnalyticTeacher().to(device)
            teacher.eval()
            print('Using analytic FR teacher (exact PSNR / log-MSE / dense error)')
        else:
            if not args.teacher_ckpt:
                raise ValueError('--teacher_ckpt is required when --teacher_mode learned')
            teacher = DLESModel(is_teacher=True, pretrained=False).to(device)
            teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=device, weights_only=False))
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            print(f"Teacher loaded from {args.teacher_ckpt}")

    # Allow overriding loss weights via environment variables (for ablation)
    w_reg = float(os.environ.get('NRPSNR_W_REG', '1.0'))
    w_rank = float(os.environ.get('NRPSNR_W_RANK', '0.25'))
    w_dgt = float(os.environ.get('NRPSNR_W_DGT', '0.75'))
    w_ddist = float(os.environ.get('NRPSNR_W_DDIST', '0.5'))
    w_gdist = float(os.environ.get('NRPSNR_W_GDIST', '0.5'))
    w_cons = float(os.environ.get('NRPSNR_W_CONS', '0.2'))
    reg_loss_type = os.environ.get('NRPSNR_REG_LOSS', args.reg_loss_type)
    w_conf = float(os.environ.get('NRPSNR_W_CONF', str(args.w_conf)))
    w_dense_global = float(os.environ.get('NRPSNR_W_DENSE_GLOBAL', str(args.w_dense_global)))
    w_group = float(os.environ.get('NRPSNR_W_GROUP', str(args.w_group)))
    w_best = float(os.environ.get('NRPSNR_W_BEST', str(args.w_best)))
    w_method_bias = float(os.environ.get('NRPSNR_W_METHOD_BIAS', str(args.w_method_bias)))
    w_vrex = float(os.environ.get('NRPSNR_W_VREX', str(args.w_vrex)))
    print(f"Ranking loss weight: {w_rank}")
    print(f"Regression loss type: {reg_loss_type}")
    print(f"Rank cross-method boost: {args.rank_cross_method_boost}")
    print(f"Rank gap weight: {args.rank_gap_weight}")
    print(f"Listwise loss weight: {args.w_listwise}")
    print(f"Listwise temperature: {args.listwise_temp}")
    print(f"Top-K loss weight: {args.w_topk}, k={args.topk_k}, margin={args.topk_margin}")
    print(f"V16 weights: conf={w_conf}, dense_global={w_dense_global}, "
          f"group={w_group}, best={w_best}, best_margin={args.best_margin}, "
          f"method_bias={w_method_bias}, vrex={w_vrex}")
    print(f"Rank margin: {args.rank_margin}")
    print(f"Min cross-method pair ratio: {args.min_cross_method_ratio}")
    print(f"Teacher distillation: {args.use_teacher_distill and args.teacher_mode != 'none'}")
    print(f"NR quality features: {args.use_nr_quality_features}")
    print(f"Error-aware pool: {args.use_error_aware_pool}")
    print(f"Difference branch: {args.use_diff_branch}")
    print(f"Feature distillation weight: {args.w_feat}")
    criterion = StudentLoss(
        w_reg=w_reg,
        w_rank=w_rank,
        w_gdist=w_gdist,
        w_dgt=w_dgt,
        w_ddist=w_ddist,
        w_cons=w_cons,
        w_listwise=args.w_listwise,
        rank_gap_weight=args.rank_gap_weight,
        rank_margin=args.rank_margin,
        listwise_temp=args.listwise_temp,
        w_topk=args.w_topk,
        topk_k=args.topk_k,
        topk_margin=args.topk_margin,
        w_feat=args.w_feat,
        reg_loss_type=reg_loss_type,
        w_conf=w_conf,
        w_dense_global=w_dense_global,
        w_group=w_group,
        w_best=w_best,
        best_margin=args.best_margin,
        w_method_bias=w_method_bias,
        w_vrex=w_vrex,
    )
    print(f"Global distill weight: {w_gdist}")
    print(f"Dense GT weight: {w_dgt}, Dense distill weight: {w_ddist}")
    resolved_config = vars(args).copy()
    resolved_config.update({
        'resolved_w_reg': w_reg,
        'resolved_w_rank': w_rank,
        'resolved_w_dgt': w_dgt,
        'resolved_w_ddist': w_ddist,
        'resolved_w_gdist': w_gdist,
        'resolved_w_cons': w_cons,
        'resolved_reg_loss_type': reg_loss_type,
        'resolved_w_conf': w_conf,
        'resolved_w_dense_global': w_dense_global,
        'resolved_w_group': w_group,
        'resolved_w_best': w_best,
        'resolved_w_method_bias': w_method_bias,
        'resolved_w_vrex': w_vrex,
    })
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(resolved_config, f, indent=2)

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()

    best_selection_score = -float('inf')
    best_epoch = 0
    best_metrics = None
    log_file = os.path.join(args.output_dir, 'training_log.json')
    logs = []
    start_epoch = 1

    latest_ckpt = os.path.join(args.output_dir, 'latest_checkpoint.pth')
    resume_path = args.resume_ckpt
    if args.auto_resume and not resume_path and os.path.exists(latest_ckpt):
        resume_path = latest_ckpt
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and 'model' in ckpt:
            student.load_state_dict(ckpt['model'])
            if 'optimizer' in ckpt:
                optimizer.load_state_dict(ckpt['optimizer'])
            if 'scheduler' in ckpt:
                scheduler.load_state_dict(ckpt['scheduler'])
            if 'scaler' in ckpt:
                scaler.load_state_dict(ckpt['scaler'])
            start_epoch = int(ckpt.get('epoch', 0)) + 1
            best_selection_score = float(ckpt.get('best_selection_score', best_selection_score))
            best_epoch = int(ckpt.get('best_epoch', best_epoch))
            best_metrics = ckpt.get('best_metrics', best_metrics)
            logs = ckpt.get('logs', logs)
            print(f"Resumed training from {resume_path} at epoch {start_epoch}/{args.epochs}")
        else:
            student.load_state_dict(ckpt)
            print(f"Loaded model weights from {resume_path}; optimizer state was not restored")

    if start_epoch > args.epochs:
        print(f"Training already complete through epoch {start_epoch - 1}/{args.epochs}")

    for epoch in range(start_epoch, args.epochs + 1):
        # Curriculum: linearly ramp augmentation from 0 to target over first 2/3 epochs
        if args.synth_aug_curriculum and args.synth_distribution_aug > 0:
            ramp_end = max(int(args.epochs * 2 / 3), 1)
            progress = min((epoch - 1) / ramp_end, 1.0)
            cur_aug = args.synth_distribution_aug * progress
            train_dataset.synth_distribution_aug = cur_aug
            if epoch <= ramp_end or epoch == args.epochs:
                print(f"  [Curriculum] epoch {epoch}: synth_aug={cur_aug:.3f}")

        student.train()
        epoch_loss = 0
        epoch_losses = {}
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            enhanced = batch['enhanced'].to(device)
            low = enhanced if args.no_lowlight_input else batch['low'].to(device)
            gt = batch['gt'].to(device)
            log_mse_gt = batch['log_mse'].to(device)
            dense_target = batch['dense_target'].to(device)
            scenes = batch['scene']
            images = batch['image']
            methods = batch['method']
            domains = batch['domain']
            psnrs = batch['psnr'].numpy().tolist()

            with autocast():
                # Student forward
                pred = student(enhanced, low)
                target = {'dense_target': dense_target, 'log_mse': log_mse_gt}

                # Teacher forward for distillation
                teacher_pred = None
                if teacher is not None:
                    with torch.no_grad():
                        teacher_pred = teacher(enhanced, gt)

                # Generate scene+image-consistent ranking pairs within batch
                rank_pairs = generate_rank_pairs(
                    scenes, images, methods, psnrs,
                    cross_method_boost=args.rank_cross_method_boost,
                    min_cross_method_ratio=args.min_cross_method_ratio
                )
                rank_pairs = {k: v.to(device) for k, v in rank_pairs.items()}
                group_targets = generate_group_targets(scenes, images, psnrs)
                group_targets = {
                    'indices': [x.to(device) for x in group_targets['indices']],
                    'psnr': [x.to(device) for x in group_targets['psnr']],
                }

                losses = criterion(
                    pred, target, teacher_pred, rank_pairs, group_targets,
                    methods=methods, domains=domains)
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

            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0
                epoch_losses[k] += v.item()

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'rank': f"{losses['rank'].item():.4f}",
                'lr': f"{scheduler.get_last_lr()[0]:.6f}"
            })

        avg_train_loss = epoch_loss / max(n_batches, 1)
        avg_losses = {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

        # Validate (main domain)
        val_metrics = validate(
            student, val_loader, criterion, device,
            selection_metric=args.selection_metric,
            no_lowlight_input=args.no_lowlight_input
        )

        # Validate (extra domain, e.g., mip360)
        val_extra_metrics = None
        if val_extra_loader is not None:
            val_extra_metrics = validate(
                student, val_extra_loader, criterion, device,
                selection_metric='neg_regret',
                no_lowlight_input=args.no_lowlight_input
            )

        # Composite score: weighted combo of main SRCC and extra (-mean_regret).
        # Stored back into val_metrics['selection_score'] so the rest of the
        # training loop (best-ckpt save, log) sees a single scalar.
        if args.selection_metric == 'composite':
            if val_extra_metrics is None:
                raise ValueError('--selection_metric=composite requires --val_manifest_extra')
            composite = (args.composite_w_main * val_metrics['srcc']
                       + args.composite_w_extra * (-val_extra_metrics['mean_regret']))
            val_metrics['selection_score'] = float(composite)
            val_metrics['selection_metric'] = 'composite'

        log_entry = {
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'val_loss': val_metrics['val_loss'],
            'plcc': val_metrics['plcc'],
            'srcc': val_metrics['srcc'],
            'rmse': val_metrics['rmse'],
            'top1_acc': val_metrics['top1_acc'],
            'top5_acc': val_metrics['top5_acc'],
            'mean_regret': val_metrics['mean_regret'],
            'median_regret': val_metrics['median_regret'],
            'max_regret': val_metrics['max_regret'],
            'n_val_groups': val_metrics['n_groups'],
            'selection_metric': val_metrics['selection_metric'],
            'selection_score': val_metrics['selection_score'],
            'component_losses': avg_losses,
        }
        if val_extra_metrics is not None:
            log_entry['val_extra'] = {
                'srcc': val_extra_metrics['srcc'],
                'plcc': val_extra_metrics['plcc'],
                'rmse': val_extra_metrics['rmse'],
                'top1_acc': val_extra_metrics['top1_acc'],
                'top5_acc': val_extra_metrics['top5_acc'],
                'mean_regret': val_extra_metrics['mean_regret'],
                'median_regret': val_extra_metrics['median_regret'],
                'n_val_groups': val_extra_metrics['n_groups'],
            }
        logs.append(log_entry)
        with open(log_file, 'w') as f:
            json.dump(logs, f, indent=2)

        print(
            f"Epoch {epoch}: train={avg_train_loss:.4f}, val={val_metrics['val_loss']:.4f}, "
            f"PLCC={val_metrics['plcc']:.4f}, SRCC={val_metrics['srcc']:.4f}, "
            f"RMSE={val_metrics['rmse']:.2f}, Top1={val_metrics['top1_acc']:.2%}, "
            f"Top5={val_metrics['top5_acc']:.2%}, Regret={val_metrics['mean_regret']:.3f}, "
            f"select[{args.selection_metric}]={val_metrics['selection_score']:.4f}"
        )
        if val_extra_metrics is not None:
            print(
                f"  [extra/{os.path.basename(args.val_manifest_extra)}] "
                f"SRCC={val_extra_metrics['srcc']:.4f}, "
                f"Top1={val_extra_metrics['top1_acc']:.2%}, "
                f"Regret={val_extra_metrics['mean_regret']:.3f}"
            )

        if val_metrics['selection_score'] > best_selection_score:
            best_selection_score = val_metrics['selection_score']
            best_epoch = epoch
            best_metrics = val_metrics
            torch.save(student.state_dict(),
                       os.path.join(args.output_dir, 'best_student.pth'))
            best_info = {
                'best_epoch': best_epoch,
                'selection_metric': args.selection_metric,
                'selection_score': best_selection_score,
                'metrics': best_metrics,
            }
            with open(os.path.join(args.output_dir, 'best_student_metrics.json'), 'w') as f:
                json.dump(best_info, f, indent=2)
            print(f"  New best {args.selection_metric}: {best_selection_score:.4f}")

        if epoch % 10 == 0:
            torch.save(student.state_dict(),
                       os.path.join(args.output_dir, f'student_epoch{epoch}.pth'))

        torch.save({
            'epoch': epoch,
            'model': student.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'best_selection_score': best_selection_score,
            'best_epoch': best_epoch,
            'best_metrics': best_metrics,
            'logs': logs,
            'config': resolved_config,
        }, latest_ckpt)

    torch.save(student.state_dict(),
               os.path.join(args.output_dir, 'final_student.pth'))
    if best_metrics is not None:
        print(
            f"\nTraining complete. Best epoch={best_epoch}, "
            f"{args.selection_metric}={best_selection_score:.4f}, "
            f"SRCC={best_metrics['srcc']:.4f}, Top1={best_metrics['top1_acc']:.2%}, "
            f"Regret={best_metrics['mean_regret']:.3f}"
        )
    else:
        print("\nTraining complete. No best checkpoint was recorded.")


if __name__ == '__main__':
    main()

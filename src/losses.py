"""Loss functions for BlindPSNR training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


PSNR_FACTOR = -4.34294


class StudentLoss(nn.Module):
    """Seven-term training objective for the NR student.

    L_S = L_reg + lambda_1 * L_gd + lambda_2 * L_dgt + lambda_3 * L_dd
        + lambda_4 * L_con + lambda_5 * L_rank + lambda_6 * L_topk
    """

    def __init__(self, w_reg=1.0, w_gdist=0.5, w_dgt=0.75, w_ddist=0.5,
                 w_cons=0.2, w_rank=0.25, w_topk=0.3,
                 topk_k=3, topk_margin=1.0, rank_gap_weight=0.25):
        super().__init__()
        self.w_reg = w_reg
        self.w_gdist = w_gdist
        self.w_dgt = w_dgt
        self.w_ddist = w_ddist
        self.w_cons = w_cons
        self.w_rank = w_rank
        self.w_topk = w_topk
        self.topk_k = topk_k
        self.topk_margin = topk_margin
        self.rank_gap_weight = rank_gap_weight

    def forward(self, pred, target, teacher_pred=None,
                rank_pairs=None, group_targets=None):
        losses = {}

        dense_pred = pred['dense_map']
        dense_gt = target['dense_target']
        if dense_pred.shape != dense_gt.shape:
            dense_gt = F.interpolate(dense_gt, size=dense_pred.shape[2:],
                                     mode='bilinear', align_corners=False)

        v = pred['confidence']
        s = pred['log_mse']
        s_gt = target['log_mse']
        loss_reg = (0.5 * torch.exp(-v) * (s - s_gt) ** 2 + 0.5 * v).mean()
        losses['reg'] = loss_reg

        loss_dgt = F.smooth_l1_loss(dense_pred, dense_gt)
        losses['dgt'] = loss_dgt

        dense_global = torch.log(torch.exp(dense_pred).mean(dim=(1, 2, 3)) + 1e-8)
        loss_cons = torch.abs(s - dense_global).mean()
        losses['cons'] = loss_cons

        if teacher_pred is not None:
            teacher_dense = teacher_pred['dense_map'].detach()
            if dense_pred.shape != teacher_dense.shape:
                teacher_dense = F.interpolate(teacher_dense,
                    size=dense_pred.shape[2:], mode='bilinear', align_corners=False)
            loss_gdist = F.smooth_l1_loss(s, teacher_pred['log_mse'].detach())
            loss_ddist = F.smooth_l1_loss(dense_pred, teacher_dense)
        else:
            loss_gdist = torch.tensor(0.0, device=s.device)
            loss_ddist = torch.tensor(0.0, device=s.device)
        losses['gdist'] = loss_gdist
        losses['ddist'] = loss_ddist

        psnr_pred = PSNR_FACTOR * s
        if rank_pairs is not None and len(rank_pairs['labels']) > 0:
            idx_i = rank_pairs['idx_i']
            idx_j = rank_pairs['idx_j']
            labels = rank_pairs['labels']
            weights = rank_pairs['weights']
            gaps = rank_pairs.get('gaps', torch.zeros_like(weights))

            pred_gap = psnr_pred[idx_i] - psnr_pred[idx_j]
            target_gap = labels * gaps

            loss_order = F.softplus(-labels * pred_gap)
            loss_gap = F.smooth_l1_loss(pred_gap, target_gap, reduction='none')
            loss_rank = (weights * (loss_order + self.rank_gap_weight * loss_gap)).mean()
        else:
            loss_rank = torch.tensor(0.0, device=s.device)
        losses['rank'] = loss_rank

        if group_targets is not None and len(group_targets['indices']) > 0 and self.w_topk > 0:
            topk_terms = []
            for idx, psnr_gt_group in zip(group_targets['indices'], group_targets['psnr']):
                if len(idx) < self.topk_k + 1:
                    continue
                pred_group = psnr_pred[idx]
                gt_group = psnr_gt_group
                k = min(self.topk_k, len(gt_group) - 1)
                _, top_idx = gt_group.topk(k)
                mask = torch.ones(len(gt_group), dtype=torch.bool, device=s.device)
                mask[top_idx] = False
                pos_pred = pred_group[top_idx]
                neg_pred = pred_group[mask]
                if neg_pred.numel() == 0:
                    continue
                diff = pos_pred.unsqueeze(1) - neg_pred.unsqueeze(0)
                topk_terms.append(F.relu(self.topk_margin - diff).mean())
            if topk_terms:
                loss_topk = torch.stack(topk_terms).mean()
            else:
                loss_topk = torch.tensor(0.0, device=s.device)
        else:
            loss_topk = torch.tensor(0.0, device=s.device)
        losses['topk'] = loss_topk

        total = (self.w_reg * loss_reg +
                 self.w_gdist * loss_gdist +
                 self.w_dgt * loss_dgt +
                 self.w_ddist * loss_ddist +
                 self.w_cons * loss_cons +
                 self.w_rank * loss_rank +
                 self.w_topk * loss_topk)

        losses['total'] = total
        return losses

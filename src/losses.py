"""Loss functions for DLES-NRPSNR training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


PSNR_FACTOR = -4.34294


class TeacherLoss(nn.Module):
    """Loss for FR teacher training.

    L_T = 1.0 * SmoothL1(D_T, d)
        + 1.0 * SmoothL1(s_T, s)
        + 0.2 * |s_T - log(mean(exp(D_T)))|   [consistency]
    """

    def __init__(self, w_dense=1.0, w_global=1.0, w_cons=0.2):
        super().__init__()
        self.w_dense = w_dense
        self.w_global = w_global
        self.w_cons = w_cons

    def forward(self, pred, target):
        """
        pred: dict with 'dense_map' [B,1,h,w], 'log_mse' [B]
        target: dict with 'dense_target' [B,1,h,w], 'log_mse' [B]
        """
        dense_pred = pred['dense_map']
        dense_gt = target['dense_target']

        # Resize dense_gt to match pred size if needed
        if dense_pred.shape != dense_gt.shape:
            dense_gt = F.interpolate(dense_gt, size=dense_pred.shape[2:],
                                     mode='bilinear', align_corners=False)

        loss_dense = F.smooth_l1_loss(dense_pred, dense_gt)
        loss_global = F.smooth_l1_loss(pred['log_mse'], target['log_mse'])

        # Consistency: global should match mean of dense
        dense_global = torch.log(torch.exp(dense_pred).mean(dim=(1, 2, 3)) + 1e-8)
        loss_cons = torch.abs(pred['log_mse'] - dense_global).mean()

        total = (self.w_dense * loss_dense +
                 self.w_global * loss_global +
                 self.w_cons * loss_cons)

        return {
            'total': total,
            'dense': loss_dense,
            'global': loss_global,
            'consistency': loss_cons,
        }


class StudentLoss(nn.Module):
    """Loss for NR student training.

    L_S = 1.0  * L_reg       [heteroscedastic regression]
        + 0.5  * L_gdist     [global distillation from teacher]
        + 0.75 * L_dgt       [dense GT supervision]
        + 0.5  * L_ddist     [dense distillation from teacher]
        + 0.2  * L_cons      [consistency]
        + 0.25 * L_rank      [pairwise PSNR ordering + gap matching, supports margin]
        + 0.0  * L_listwise  [group-level listwise candidate selection]
        + 0.0  * L_topk      [top-K contrastive: push top-k above rest by margin]
        + 0.0  * L_align     [auxiliary ranking-head alignment, disabled by default]
        + 0.0  * L_feat      [FPN-level feature distillation from teacher]
    """

    def __init__(self, w_reg=1.0, w_gdist=0.5, w_dgt=0.75, w_ddist=0.5,
                 w_cons=0.2, w_rank=0.25, w_listwise=0.0, w_align=0.0,
                 w_topk=0.0, topk_k=3, topk_margin=1.0,
                 rank_gap_weight=0.25, rank_margin=0.0, listwise_temp=0.5,
                 w_feat=0.0, reg_loss_type='hetero', w_conf=0.0,
                 w_dense_global=0.0, w_group=0.0, w_best=0.0,
                 best_margin=0.25, w_method_bias=0.0, w_vrex=0.0):
        super().__init__()
        self.w_reg = w_reg
        self.w_gdist = w_gdist
        self.w_dgt = w_dgt
        self.w_ddist = w_ddist
        self.w_cons = w_cons
        self.w_rank = w_rank
        self.w_listwise = w_listwise
        self.w_align = w_align
        self.w_topk = w_topk
        self.topk_k = topk_k
        self.topk_margin = topk_margin
        self.rank_gap_weight = rank_gap_weight
        self.rank_margin = rank_margin
        self.listwise_temp = listwise_temp
        self.w_feat = w_feat
        self.reg_loss_type = reg_loss_type
        self.w_conf = w_conf
        self.w_dense_global = w_dense_global
        self.w_group = w_group
        self.w_best = w_best
        self.best_margin = best_margin
        self.w_method_bias = w_method_bias
        self.w_vrex = w_vrex

    def forward(self, pred, target, teacher_pred=None,
                rank_pairs=None, group_targets=None, methods=None, domains=None):
        """
        pred: student output dict
        target: GT targets dict
        teacher_pred: frozen teacher output dict (optional)
        rank_pairs: list of (i, j, label, weight) for ranking (optional)
        """
        losses = {}

        dense_pred = pred['dense_map']
        dense_gt = target['dense_target']
        if dense_pred.shape != dense_gt.shape:
            dense_gt = F.interpolate(dense_gt, size=dense_pred.shape[2:],
                                     mode='bilinear', align_corners=False)

        # L_reg: global log-MSE regression.  The legacy heteroscedastic mode is
        # kept as default for checkpoint compatibility; v16 uses smooth_l1.
        v = pred['confidence']  # log-variance
        s = pred['log_mse']
        s_gt = target['log_mse']
        if self.reg_loss_type == 'smooth_l1':
            loss_reg = F.smooth_l1_loss(s, s_gt)
        elif self.reg_loss_type == 'mse':
            loss_reg = F.mse_loss(s, s_gt)
        elif self.reg_loss_type == 'hetero':
            loss_reg = (0.5 * torch.exp(-v) * (s - s_gt) ** 2 + 0.5 * v).mean()
        else:
            raise ValueError(f'Unsupported reg_loss_type: {self.reg_loss_type}')
        losses['reg'] = loss_reg

        # Optional confidence calibration.  This prevents the confidence head
        # from becoming the primary way to reduce heteroscedastic loss.
        if self.w_conf > 0:
            err_var = (s - s_gt).detach().pow(2).clamp_min(1e-6)
            target_log_var = torch.log(err_var).clamp(-6.0, 2.0)
            loss_conf = F.smooth_l1_loss(v, target_log_var)
        else:
            loss_conf = torch.tensor(0.0, device=s.device)
        losses['conf'] = loss_conf

        # L_dgt: dense GT supervision
        loss_dgt = F.smooth_l1_loss(dense_pred, dense_gt)
        losses['dgt'] = loss_dgt

        # L_cons: consistency
        dense_global = torch.log(torch.exp(dense_pred).mean(dim=(1, 2, 3)) + 1e-8)
        loss_cons = torch.abs(s - dense_global).mean()
        losses['cons'] = loss_cons

        # L_dense_global: make the dense map's log-mean-exp match the same
        # crop-level target as the scalar head.  This turns dense supervision
        # into support for the final PSNR score instead of a competing task.
        loss_dense_global = F.smooth_l1_loss(dense_global, s_gt)
        losses['dense_global'] = loss_dense_global

        # Teacher distillation losses
        if teacher_pred is not None:
            teacher_dense = teacher_pred['dense_map'].detach()
            if dense_pred.shape != teacher_dense.shape:
                teacher_dense = F.interpolate(teacher_dense,
                    size=dense_pred.shape[2:], mode='bilinear', align_corners=False)

            loss_gdist = F.smooth_l1_loss(s, teacher_pred['log_mse'].detach())
            loss_ddist = F.smooth_l1_loss(dense_pred, teacher_dense)
            losses['gdist'] = loss_gdist
            losses['ddist'] = loss_ddist
        else:
            loss_gdist = torch.tensor(0.0, device=s.device)
            loss_ddist = torch.tensor(0.0, device=s.device)
            losses['gdist'] = loss_gdist
            losses['ddist'] = loss_ddist

        # L_rank: pairwise PSNR ranking on the exact scalar used at evaluation
        psnr_pred = PSNR_FACTOR * s
        if rank_pairs is not None and len(rank_pairs['labels']) > 0:
            idx_i = rank_pairs['idx_i']
            idx_j = rank_pairs['idx_j']
            labels = rank_pairs['labels']
            weights = rank_pairs['weights']
            gaps = rank_pairs.get('gaps')
            if gaps is None:
                gaps = torch.zeros_like(weights)

            pred_gap = psnr_pred[idx_i] - psnr_pred[idx_j]
            target_gap = labels * gaps

            if self.rank_margin > 0:
                loss_order = F.relu(self.rank_margin - labels * pred_gap)
            else:
                loss_order = F.softplus(-labels * pred_gap)
            loss_gap = F.smooth_l1_loss(pred_gap, target_gap, reduction='none')
            loss_rank = (weights * (loss_order + self.rank_gap_weight * loss_gap)).mean()
            losses['rank'] = loss_rank
        else:
            loss_rank = torch.tensor(0.0, device=s.device)
            losses['rank'] = loss_rank

        # L_listwise: group-level selection distribution
        if group_targets is not None and len(group_targets['indices']) > 0:
            listwise_terms = []
            temp = max(float(self.listwise_temp), 1e-3)
            for idx, psnr_gt_group in zip(group_targets['indices'], group_targets['psnr']):
                pred_group = psnr_pred[idx] / temp
                target_group = psnr_gt_group / temp
                target_probs = torch.softmax(target_group, dim=0)
                log_probs = F.log_softmax(pred_group, dim=0)
                gap = (psnr_gt_group.max() - psnr_gt_group.min()).detach()
                weight = torch.clamp(gap / 2.0, min=0.5, max=2.0)
                listwise_terms.append(weight * (-(target_probs * log_probs).sum()))

            loss_listwise = torch.stack(listwise_terms).mean()
            losses['listwise'] = loss_listwise
        else:
            loss_listwise = torch.tensor(0.0, device=s.device)
            losses['listwise'] = loss_listwise

        # L_align: rank-score alignment
        loss_align = F.smooth_l1_loss(pred['ranking'], psnr_pred.detach())
        losses['align'] = loss_align

        # L_topk: top-K contrastive loss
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
                pos_pred = pred_group[top_idx]   # [k]
                neg_pred = pred_group[mask]       # [n-k]
                if neg_pred.numel() == 0:
                    continue
                diff = pos_pred.unsqueeze(1) - neg_pred.unsqueeze(0)  # [k, n-k]
                topk_terms.append(F.relu(self.topk_margin - diff).mean())
            if topk_terms:
                loss_topk = torch.stack(topk_terms).mean()
            else:
                loss_topk = torch.tensor(0.0, device=s.device)
            losses['topk'] = loss_topk
        else:
            loss_topk = torch.tensor(0.0, device=s.device)
            losses['topk'] = loss_topk

        # L_group: group-centered PSNR calibration.  This preserves scalar
        # calibration while directly supervising within-image candidate order.
        if group_targets is not None and len(group_targets['indices']) > 0 and self.w_group > 0:
            group_terms = []
            for idx, psnr_gt_group in zip(group_targets['indices'], group_targets['psnr']):
                if len(idx) < 2:
                    continue
                pred_group = psnr_pred[idx]
                gt_group = psnr_gt_group
                scale = (gt_group.max() - gt_group.min()).detach().clamp_min(1.0)
                pred_centered = (pred_group - pred_group.mean()) / scale
                gt_centered = (gt_group - gt_group.mean()) / scale
                group_terms.append(F.smooth_l1_loss(pred_centered, gt_centered))
            if group_terms:
                loss_group = torch.stack(group_terms).mean()
            else:
                loss_group = torch.tensor(0.0, device=s.device)
        else:
            loss_group = torch.tensor(0.0, device=s.device)
        losses['group'] = loss_group

        # L_best: best-vs-rest soft margin for Top-1 selection.
        if group_targets is not None and len(group_targets['indices']) > 0 and self.w_best > 0:
            best_terms = []
            for idx, psnr_gt_group in zip(group_targets['indices'], group_targets['psnr']):
                if len(idx) < 2:
                    continue
                pred_group = psnr_pred[idx]
                gt_group = psnr_gt_group
                best_local = torch.argmax(gt_group)
                neg_mask = torch.ones(len(gt_group), dtype=torch.bool, device=s.device)
                neg_mask[best_local] = False
                gaps = (gt_group[best_local] - gt_group[neg_mask]).detach()
                valid = gaps > 0.1
                if valid.sum() == 0:
                    continue
                diffs = pred_group[best_local] - pred_group[neg_mask][valid]
                weights = torch.clamp(gaps[valid] / 2.0, min=0.5, max=2.0)
                best_terms.append((weights * F.softplus(self.best_margin - diffs)).mean())
            if best_terms:
                loss_best = torch.stack(best_terms).mean()
            else:
                loss_best = torch.tensor(0.0, device=s.device)
        else:
            loss_best = torch.tensor(0.0, device=s.device)
        losses['best'] = loss_best

        # L_method_bias: penalize variance of per-method prediction bias
        # so all methods share a similar systematic offset
        if methods is not None and self.w_method_bias > 0:
            method_biases = {}
            for m in set(methods):
                mask = [i for i, mi in enumerate(methods) if mi == m]
                if len(mask) < 2:
                    continue
                idx = torch.tensor(mask, device=s.device)
                method_biases[m] = (psnr_pred[idx] - PSNR_FACTOR * s_gt[idx]).mean()
            if len(method_biases) >= 2:
                bias_vals = torch.stack(list(method_biases.values()))
                loss_method_bias = bias_vals.var()
            else:
                loss_method_bias = torch.tensor(0.0, device=s.device)
        else:
            loss_method_bias = torch.tensor(0.0, device=s.device)
        losses['method_bias'] = loss_method_bias

        # L_vrex: equalize robust PSNR regression risk across acquisition
        # domains and enhancement methods. This discourages a checkpoint from
        # improving the average by becoming systematically worse on one group.
        per_sample_risk = F.smooth_l1_loss(
            psnr_pred, PSNR_FACTOR * s_gt, reduction='none')

        def group_risk_variance(labels):
            if labels is None:
                return torch.tensor(0.0, device=s.device)
            group_risks = []
            for label in set(labels):
                members = [i for i, value in enumerate(labels) if value == label]
                if len(members) < 2:
                    continue
                idx = torch.tensor(members, device=s.device)
                group_risks.append(per_sample_risk[idx].mean())
            if len(group_risks) < 2:
                return torch.tensor(0.0, device=s.device)
            return torch.stack(group_risks).var(unbiased=False)

        loss_vrex_domain = group_risk_variance(domains)
        loss_vrex_method = group_risk_variance(methods)
        loss_vrex = 0.5 * (loss_vrex_domain + loss_vrex_method)
        losses['vrex_domain'] = loss_vrex_domain
        losses['vrex_method'] = loss_vrex_method
        losses['vrex'] = loss_vrex

        # L_feat: FPN-level feature distillation
        teacher_feats = teacher_pred.get('features', []) if teacher_pred is not None else []
        if self.w_feat > 0 and 'features' in pred and len(teacher_feats) > 0 and len(pred['features']) > 0:
            feat_loss_terms = []
            for s_feat, t_feat in zip(pred['features'], teacher_feats):
                t_feat = t_feat.detach()
                if s_feat.shape != t_feat.shape:
                    t_feat = F.interpolate(t_feat, size=s_feat.shape[2:],
                                           mode='bilinear', align_corners=False)
                # Normalize before L2 to avoid magnitude mismatch
                s_norm = F.normalize(s_feat.flatten(2), dim=2)
                t_norm = F.normalize(t_feat.flatten(2), dim=2)
                feat_loss_terms.append(F.mse_loss(s_norm, t_norm))
            if feat_loss_terms:
                loss_feat = torch.stack(feat_loss_terms).mean()
            else:
                loss_feat = torch.tensor(0.0, device=s.device)
            losses['feat'] = loss_feat
        else:
            loss_feat = torch.tensor(0.0, device=s.device)
            losses['feat'] = loss_feat

        # Total
        total = (self.w_reg * loss_reg +
                 self.w_conf * loss_conf +
                 self.w_gdist * loss_gdist +
                 self.w_dgt * loss_dgt +
                 self.w_dense_global * loss_dense_global +
                 self.w_ddist * loss_ddist +
                 self.w_cons * loss_cons +
                 self.w_rank * loss_rank +
                 self.w_listwise * loss_listwise +
                 self.w_align * loss_align +
                 self.w_topk * loss_topk +
                 self.w_group * loss_group +
                 self.w_best * loss_best +
                 self.w_method_bias * loss_method_bias +
                 self.w_vrex * loss_vrex +
                 self.w_feat * loss_feat)

        losses['total'] = total
        return losses

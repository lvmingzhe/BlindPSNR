"""Analytic full-reference teacher grounded in the exact PSNR definition.

This teacher is intended as a first-step debugging baseline / supervisor:
- Global score is computed analytically from full-image MSE, so it matches GT PSNR
- Dense map is computed analytically from local pooled MSE
- Ranking score is the exact PSNR itself

It removes unnecessary regression noise from the FR teacher and lets the
student focus on learning the NR mapping.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnalyticTeacher(nn.Module):
    """Exact FR teacher based on the PSNR formula.

    Inputs:
        enhanced: [B, 3, H, W] in [0, 1]
        gt:       [B, 3, H, W] in [0, 1]

    Outputs:
        dense_map: local log-MSE map at 1 / pool_size resolution
        log_mse:   exact global log-MSE
        confidence: zeros
        ranking:   exact PSNR
        features:  empty placeholder for API compatibility
    """

    PSNR_SCALE = -10.0 / math.log(10.0)  # -4.34294...

    def __init__(self, pool_size: int = 8, border_crop: int = 8,
                 dense_eps: float = 1e-6, global_eps: float = 1e-10,
                 smooth_kernel_size: int = 3, smooth_sigma: float = 1.0):
        super().__init__()
        self.pool_size = pool_size
        self.border_crop = border_crop
        self.dense_eps = dense_eps
        self.global_eps = global_eps

        kernel = self._build_gaussian_kernel(smooth_kernel_size, smooth_sigma)
        self.register_buffer('gaussian_kernel', kernel, persistent=False)
        self.smooth_padding = smooth_kernel_size // 2

    @staticmethod
    def _build_gaussian_kernel(kernel_size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
        g = g / g.sum()
        kernel_2d = torch.outer(g, g)
        kernel_2d = kernel_2d / kernel_2d.sum()
        return kernel_2d.view(1, 1, kernel_size, kernel_size)

    def _global_log_mse(self, enhanced: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        if self.border_crop > 0 and enhanced.shape[-2] > 2 * self.border_crop and enhanced.shape[-1] > 2 * self.border_crop:
            enhanced = enhanced[:, :, self.border_crop:-self.border_crop, self.border_crop:-self.border_crop]
            gt = gt[:, :, self.border_crop:-self.border_crop, self.border_crop:-self.border_crop]

        mse = ((enhanced - gt) ** 2).mean(dim=(1, 2, 3))
        return torch.log(mse.clamp_min(self.global_eps))

    def _dense_log_mse(self, enhanced: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        per_pixel_mse = ((enhanced - gt) ** 2).mean(dim=1, keepdim=True)
        pooled = F.avg_pool2d(per_pixel_mse, kernel_size=self.pool_size, stride=self.pool_size)
        pooled = F.conv2d(pooled, self.gaussian_kernel, padding=self.smooth_padding)
        return torch.log(pooled.clamp_min(self.dense_eps))

    def forward(self, enhanced: torch.Tensor, gt: torch.Tensor):
        log_mse = self._global_log_mse(enhanced, gt)
        dense_map = self._dense_log_mse(enhanced, gt)
        psnr = self.PSNR_SCALE * log_mse
        zeros = torch.zeros_like(log_mse)
        return {
            'dense_map': dense_map,
            'log_mse': log_mse,
            'confidence': zeros,
            'ranking': psnr,
            'features': [],
        }

    def predict_psnr(self, enhanced: torch.Tensor, gt: torch.Tensor):
        out = self.forward(enhanced, gt)
        sigma = torch.zeros_like(out['log_mse'])
        return out['ranking'], sigma, out['ranking']

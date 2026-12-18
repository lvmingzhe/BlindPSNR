"""BlindPSNR network architecture (ConvNeXt-Tiny + windowed cross-attention + FPN).

Includes:
- DLESModel: shared ConvNeXt-Tiny backbone with two 3-channel forward passes,
  windowed cross-attention fusion (strides 8/16/32), FPN decoder, and global head.
- InputNorm / build_blindpsnr: pre-backbone channel-mean recentering wrapper
  for the revised brightness-conditioned BlindPSNR v2.0 predictor.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class WindowedCrossAttention(nn.Module):
    """Windowed cross-attention block for feature fusion."""

    def __init__(self, dim, num_heads=4, window_size=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

        self.dw_conv_q = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.dw_conv_kv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 4, dim, 1),
            nn.GELU(),
        )

    def forward(self, query_feat, ref_feat):
        """
        query_feat: [B, C, H, W] - features from query image
        ref_feat: [B, C, H, W] - features from reference image
        """
        B, C, H, W = query_feat.shape
        ws = self.window_size

        # Pad to multiple of window size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            query_feat = F.pad(query_feat, (0, pad_w, 0, pad_h))
            ref_feat = F.pad(ref_feat, (0, pad_w, 0, pad_h))
        Hp, Wp = query_feat.shape[2], query_feat.shape[3]

        # Depthwise conv pre-processing
        q_conv = self.dw_conv_q(query_feat)
        kv_conv = self.dw_conv_kv(ref_feat)

        # Reshape to windows: [B*nH*nW, ws*ws, C]
        nH, nW = Hp // ws, Wp // ws
        q_win = q_conv.reshape(B, C, nH, ws, nW, ws).permute(0, 2, 4, 3, 5, 1)
        q_win = q_win.reshape(B * nH * nW, ws * ws, C)
        kv_win = kv_conv.reshape(B, C, nH, ws, nW, ws).permute(0, 2, 4, 3, 5, 1)
        kv_win = kv_win.reshape(B * nH * nW, ws * ws, C)

        # LayerNorm
        q_win = self.norm_q(q_win)
        kv_win = self.norm_kv(kv_win)

        # Multi-head attention
        Q = self.q_proj(q_win).reshape(-1, ws * ws, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(kv_win).reshape(-1, ws * ws, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(kv_win).reshape(-1, ws * ws, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attended = (attn @ V).transpose(1, 2).reshape(-1, ws * ws, C)
        attended = self.out_proj(attended)

        # Reshape back: [B, C, Hp, Wp]
        attended = attended.reshape(B, nH, nW, ws, ws, C).permute(0, 5, 1, 3, 2, 4)
        attended = attended.reshape(B, C, Hp, Wp)

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            attended = attended[:, :, :H, :W]
            query_feat = query_feat[:, :, :H, :W]

        # Fusion: [query, attended, |diff|, hadamard]
        diff = torch.abs(query_feat - attended)
        hadamard = query_feat * attended
        fused = self.fusion(torch.cat([query_feat, attended, diff, hadamard], dim=1))

        return fused


class FPNDecoder(nn.Module):
    """FPN-style top-down decoder."""

    def __init__(self, in_channels_list, out_channels=128):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()

        for in_ch in in_channels_list:
            self.lateral_convs.append(nn.Conv2d(in_ch, out_channels, 1))
            self.output_convs.append(nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, 1, 1),
                nn.GELU(),
            ))

    def forward(self, features):
        """features: list of [B, C_i, H_i, W_i] from high-res to low-res."""
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down path
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1], size=laterals[i].shape[2:],
                mode='bilinear', align_corners=False
            )

        outputs = [conv(lat) for conv, lat in zip(self.output_convs, laterals)]
        return outputs


class DenseErrorHead(nn.Module):
    """Predicts dense local log-MSE map."""

    def __init__(self, in_channels=128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x):
        return self.head(x)  # [B, 1, H/8, W/8]


class ErrorAwarePool(nn.Module):
    """Spatial attention pooling guided by dense error map prediction.

    Instead of simple GAP, learns to weight spatial locations by their
    predicted error magnitude — high-error regions contribute more to
    the global quality score.
    """

    def __init__(self, feat_channels=128, dense_channels=1):
        super().__init__()
        # Learn attention from both the feature map and dense error prediction
        self.attn = nn.Sequential(
            nn.Conv2d(feat_channels + dense_channels, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, feat, dense_map):
        """
        feat: [B, C, H, W] FPN feature map
        dense_map: [B, 1, H', W'] dense error prediction (may differ in size)
        Returns: [B, C] pooled features
        """
        # Align dense_map to feature resolution
        if dense_map.shape[2:] != feat.shape[2:]:
            dense_map = F.interpolate(dense_map, size=feat.shape[2:],
                                      mode='bilinear', align_corners=False)
        # Compute spatial attention weights
        attn_in = torch.cat([feat, dense_map], dim=1)
        attn_weights = self.attn(attn_in).sigmoid()  # [B, 1, H, W]
        # Weighted average pooling
        pooled = (feat * attn_weights).sum(dim=(2, 3)) / (attn_weights.sum(dim=(2, 3)) + 1e-6)
        return pooled


class GlobalHead(nn.Module):
    """Global log-MSE + confidence + ranking heads.

    When deep=True, adds a shared residual MLP trunk before per-task heads.
    When deep=False (default), uses the original shallow architecture for
    backward compatibility with existing checkpoints.
    """

    def __init__(self, in_channels=256, deep=False):
        super().__init__()
        self.deep = deep

        if deep:
            self.trunk = nn.Sequential(
                nn.Linear(in_channels, 256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.GELU(),
            )
            self.trunk_skip = nn.Linear(in_channels, 256) if in_channels != 256 else nn.Identity()
            head_in = 256
        else:
            head_in = in_channels

        self.log_mse_head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.ranking_head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        """x: [B, in_channels] pooled features."""
        if self.deep:
            h = self.trunk(x) + self.trunk_skip(x)
        else:
            h = x
        log_mse = self.log_mse_head(h).squeeze(-1)       # [B]
        confidence = self.confidence_head(h).squeeze(-1)  # [B]
        confidence = confidence.clamp(-6, 2)
        ranking = self.ranking_head(h).squeeze(-1)        # [B]
        return log_mse, confidence, ranking


class NRQualityFeatureExtractor(nn.Module):
    """Handcrafted no-reference quality cues derived from (enhanced, low)."""

    num_features = 17

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer(
            'sobel_x',
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 8.0,
            persistent=False,
        )
        self.register_buffer(
            'sobel_y',
            torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 8.0,
            persistent=False,
        )
        self.register_buffer(
            'laplacian',
            torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3),
            persistent=False,
        )

    def _luma(self, x):
        weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return (x * weights).sum(dim=1, keepdim=True)

    def _gradients(self, x):
        sobel_x = self.sobel_x.to(dtype=x.dtype)
        sobel_y = self.sobel_y.to(dtype=x.dtype)
        gx = F.conv2d(x, sobel_x, padding=1)
        gy = F.conv2d(x, sobel_y, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + self.eps)
        return gx, gy, mag

    def forward(self, enhanced, low):
        lum_enh = self._luma(enhanced)
        lum_low = self._luma(low)
        delta_lum = lum_enh - lum_low
        residual = enhanced - low

        gx_enh, gy_enh, grad_enh = self._gradients(lum_enh)
        gx_low, gy_low, grad_low = self._gradients(lum_low)

        lap_kernel = self.laplacian.to(dtype=lum_enh.dtype)
        lap_enh = F.conv2d(lum_enh, lap_kernel, padding=1)
        lap_low = F.conv2d(lum_low, lap_kernel, padding=1)

        flat_thresh = grad_low.mean(dim=(2, 3), keepdim=True)
        flat_mask = (grad_low < flat_thresh).to(lum_enh.dtype)
        flat_noise = (lap_enh.abs() * flat_mask).sum(dim=(1, 2, 3)) / flat_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)

        rgb_mean = enhanced.mean(dim=(2, 3))
        gray_mean = rgb_mean.mean(dim=1, keepdim=True)
        color_cast = (rgb_mean - gray_mean).abs().mean(dim=1)

        lum_enh_std = lum_enh.std(dim=(1, 2, 3), unbiased=False)
        lum_low_std = lum_low.std(dim=(1, 2, 3), unbiased=False)
        grad_enh_mean = grad_enh.mean(dim=(1, 2, 3))
        grad_low_mean = grad_low.mean(dim=(1, 2, 3))

        edge_cos = ((gx_enh * gx_low + gy_enh * gy_low) / (grad_enh * grad_low + self.eps)).mean(dim=(1, 2, 3))
        edge_cos = edge_cos.clamp(-1.0, 1.0)

        clip_dark = (enhanced < 0.02).to(lum_enh.dtype).mean(dim=(1, 2, 3))
        clip_bright = (enhanced > 0.98).to(lum_enh.dtype).mean(dim=(1, 2, 3))

        feats = [
            lum_enh.mean(dim=(1, 2, 3)),
            lum_enh_std,
            delta_lum.mean(dim=(1, 2, 3)),
            delta_lum.std(dim=(1, 2, 3), unbiased=False),
            torch.log1p(delta_lum.abs().mean(dim=(1, 2, 3))),
            torch.log1p((delta_lum ** 2).mean(dim=(1, 2, 3))),
            torch.log1p(residual.abs().mean(dim=(1, 2, 3))),
            torch.log1p((residual ** 2).mean(dim=(1, 2, 3))),
            torch.log1p((grad_enh - grad_low).abs().mean(dim=(1, 2, 3))),
            torch.log((grad_enh_mean + self.eps) / (grad_low_mean + self.eps)),
            torch.log((lum_enh_std + self.eps) / (lum_low_std + self.eps)),
            torch.log1p((lap_enh - lap_low).abs().mean(dim=(1, 2, 3))),
            clip_dark,
            clip_bright,
            color_cast,
            torch.log1p(flat_noise),
            edge_cos,
        ]
        return torch.stack(feats, dim=1)


class DLESModel(nn.Module):
    """Dense Local-Error Student / Teacher base model.

    When is_teacher=True: takes (enhanced, gt) pair [FR mode].
    When is_teacher=False: takes (low_light, enhanced) pair [NR mode].

    Architecture:
    - Shared ConvNeXt-Tiny backbone (two copies for each input)
    - Windowed cross-attention at stages 1, 2, 3
    - FPN decoder
    - Dense error map head
    - Global log-MSE / confidence / ranking heads
    """

    # Path to locally cached pretrained weights
    PRETRAINED_PATH = os.path.expanduser(
        '~/.cache/huggingface/hub/models--timm--convnext_tiny.fb_in22k_ft_in1k'
        '/snapshots/main/model.safetensors'
    )

    VALID_FUSION_MODES = (
        'cross_attn', 'early_concat', 'feat_diff', 'feat_concat',
        'siamese_pool', 'single',
    )

    def __init__(self, is_teacher=False, pretrained=True, use_nr_quality_features=False,
                 use_error_aware_pool=False, use_diff_branch=False,
                 use_input_norm=False, fusion_mode='cross_attn'):
        super().__init__()
        if fusion_mode not in self.VALID_FUSION_MODES:
            raise ValueError(f"fusion_mode must be one of {self.VALID_FUSION_MODES}")
        self.is_teacher = is_teacher
        self.fusion_mode = fusion_mode
        self.use_nr_quality_features = use_nr_quality_features and not is_teacher
        self.use_error_aware_pool = use_error_aware_pool and not is_teacher
        self.use_diff_branch = use_diff_branch and not is_teacher
        self.use_input_norm = use_input_norm

        # Learnable instance normalization to reduce sensitivity to global
        # brightness/contrast shifts (helps generalize to MSR-like methods)
        if self.use_input_norm:
            self.input_norm = nn.InstanceNorm2d(3, affine=True)

        # ConvNeXt-Tiny backbone (shared weights for both inputs)
        backbone = timm.create_model(
            'convnext_tiny',
            pretrained=False,
            features_only=True,
        )

        # Load pretrained weights from local cache if available
        if pretrained and os.path.exists(self.PRETRAINED_PATH):
            from safetensors.torch import load_file
            sd = load_file(self.PRETRAINED_PATH)
            # Remap keys: "stages.0." -> "stages_0.", "stem." -> "stem_"
            remapped = {}
            for k, v in sd.items():
                new_k = k
                for i in range(4):
                    new_k = new_k.replace(f'stages.{i}.', f'stages_{i}.')
                new_k = new_k.replace('stem.', 'stem_')
                remapped[new_k] = v
            missing, unexpected = backbone.load_state_dict(remapped, strict=False)
            loaded = len(sd) - len(unexpected)
            print(f"Loaded {loaded} pretrained ConvNeXt-Tiny keys "
                  f"(skipped {len(unexpected)} head keys)")
        elif pretrained:
            print("Warning: Pretrained weights not found at "
                  f"{self.PRETRAINED_PATH}. Using random init.")

        self.backbone = backbone

        # Get channel dims from backbone
        # ConvNeXt-Tiny stages: [96, 192, 384, 768]
        stage_dims = [96, 192, 384, 768]

        # early_concat: widen stem from 3→6 channels, duplicate pretrained weights
        if fusion_mode == 'early_concat':
            old_stem_conv = self.backbone.stem_0
            new_stem = nn.Conv2d(6, 96, kernel_size=old_stem_conv.kernel_size,
                                 stride=old_stem_conv.stride, padding=old_stem_conv.padding)
            with torch.no_grad():
                new_stem.weight[:, :3] = old_stem_conv.weight
                new_stem.weight[:, 3:] = old_stem_conv.weight
                if old_stem_conv.bias is not None:
                    new_stem.bias.copy_(old_stem_conv.bias)
            self.backbone.stem_0 = new_stem

        # Cross-attention at stages 1, 2, 3 (only for cross_attn mode)
        if fusion_mode == 'cross_attn':
            self.cross_attn_1 = WindowedCrossAttention(stage_dims[1], num_heads=4, window_size=8)
            self.cross_attn_2 = WindowedCrossAttention(stage_dims[2], num_heads=8, window_size=4)
            self.cross_attn_3 = WindowedCrossAttention(stage_dims[3], num_heads=8, window_size=2)

        # feat_concat: 1x1 conv to project 2C→C at each scale
        if fusion_mode == 'feat_concat':
            self.feat_proj_1 = nn.Conv2d(stage_dims[1] * 2, stage_dims[1], 1)
            self.feat_proj_2 = nn.Conv2d(stage_dims[2] * 2, stage_dims[2], 1)
            self.feat_proj_3 = nn.Conv2d(stage_dims[3] * 2, stage_dims[3], 1)

        # siamese_pool: MLP head instead of FPN
        if fusion_mode == 'siamese_pool':
            pool_dim = stage_dims[3] * 4  # [g^E; g^L; |g^E-g^L|; g^E*g^L]
            self.siamese_mlp = nn.Sequential(
                nn.Linear(pool_dim, 256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.GELU(),
            )

        # FPN + dense head for all spatial fusion modes
        use_fpn = fusion_mode in ('cross_attn', 'early_concat', 'feat_diff',
                                   'feat_concat', 'single')
        if use_fpn:
            self.fpn = FPNDecoder(
                in_channels_list=[stage_dims[1], stage_dims[2], stage_dims[3]],
                out_channels=128,
            )
        else:
            self.fpn = None

        # Dense error map head (not used in siamese_pool)
        if use_fpn:
            self.dense_head = DenseErrorHead(128)
        else:
            self.dense_head = None

        # Global pooling
        global_feat_dim = 0
        if fusion_mode == 'siamese_pool':
            global_feat_dim += 256  # from siamese_mlp
        elif self.use_error_aware_pool:
            self.eap_p1 = ErrorAwarePool(128, 1)
            self.eap_p3 = ErrorAwarePool(128, 1)
            self.gem_pool = None
            global_feat_dim += 256
        else:
            self.gem_pool = nn.AdaptiveAvgPool2d(1)
            global_feat_dim += 256

        # Difference branch: lightweight encoder on |enhanced - low|
        if self.use_diff_branch:
            self.diff_encoder = nn.Sequential(
                nn.Conv2d(3, 32, 7, stride=4, padding=3),
                nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            global_feat_dim += 64

        # NR quality features
        if self.use_nr_quality_features:
            self.nr_quality_features = NRQualityFeatureExtractor()
            self.nr_quality_proj = nn.Sequential(
                nn.Linear(self.nr_quality_features.num_features, 64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            global_feat_dim += 64
        else:
            self.nr_quality_features = None
            self.nr_quality_proj = None

        use_deep_head = self.use_error_aware_pool or self.use_diff_branch
        self.global_head = GlobalHead(in_channels=global_feat_dim, deep=use_deep_head)

    def _extract_features(self, x):
        """Extract multi-scale features from backbone."""
        if self.use_input_norm:
            x = self.input_norm(x)
        feats = self.backbone(x)
        # feats: list of [B, C_i, H_i, W_i] for stages 0-3
        return feats

    def _fpn_pool(self, fpn_outs, dense_map):
        """Standard FPN pooling path shared by spatial fusion modes."""
        if self.use_error_aware_pool:
            g1 = self.eap_p1(fpn_outs[0], dense_map)
            g3 = self.eap_p3(fpn_outs[2], dense_map)
        else:
            g1 = self.gem_pool(fpn_outs[0]).flatten(1)
            g3 = self.gem_pool(fpn_outs[2]).flatten(1)
        return torch.cat([g1, g3], dim=1)

    def forward(self, input_a, input_b):
        """
        For teacher: input_a=enhanced, input_b=gt
        For student: input_a=enhanced, input_b=low_light
        """
        mode = self.fusion_mode
        dense_map = None
        fpn_outs = None

        if mode == 'cross_attn':
            feats_a = self._extract_features(input_a)
            feats_b = self._extract_features(input_b)
            fused_1 = self.cross_attn_1(feats_a[1], feats_b[1])
            fused_2 = self.cross_attn_2(feats_a[2], feats_b[2])
            fused_3 = self.cross_attn_3(feats_a[3], feats_b[3])
            fpn_outs = self.fpn([fused_1, fused_2, fused_3])
            dense_map = self.dense_head(fpn_outs[0])
            global_feat = self._fpn_pool(fpn_outs, dense_map)

        elif mode == 'early_concat':
            x = torch.cat([input_a, input_b], dim=1)  # [B, 6, H, W]
            feats = self.backbone(x)
            fpn_outs = self.fpn([feats[1], feats[2], feats[3]])
            dense_map = self.dense_head(fpn_outs[0])
            global_feat = self._fpn_pool(fpn_outs, dense_map)

        elif mode == 'feat_diff':
            feats_a = self._extract_features(input_a)
            feats_b = self._extract_features(input_b)
            diff_1 = torch.abs(feats_a[1] - feats_b[1])
            diff_2 = torch.abs(feats_a[2] - feats_b[2])
            diff_3 = torch.abs(feats_a[3] - feats_b[3])
            fpn_outs = self.fpn([diff_1, diff_2, diff_3])
            dense_map = self.dense_head(fpn_outs[0])
            global_feat = self._fpn_pool(fpn_outs, dense_map)

        elif mode == 'feat_concat':
            feats_a = self._extract_features(input_a)
            feats_b = self._extract_features(input_b)
            cat_1 = self.feat_proj_1(torch.cat([feats_a[1], feats_b[1]], dim=1))
            cat_2 = self.feat_proj_2(torch.cat([feats_a[2], feats_b[2]], dim=1))
            cat_3 = self.feat_proj_3(torch.cat([feats_a[3], feats_b[3]], dim=1))
            fpn_outs = self.fpn([cat_1, cat_2, cat_3])
            dense_map = self.dense_head(fpn_outs[0])
            global_feat = self._fpn_pool(fpn_outs, dense_map)

        elif mode == 'siamese_pool':
            feats_a = self._extract_features(input_a)
            feats_b = self._extract_features(input_b)
            gap = nn.AdaptiveAvgPool2d(1)
            g_a = gap(feats_a[3]).flatten(1)  # [B, 768]
            g_b = gap(feats_b[3]).flatten(1)
            cat_feat = torch.cat([g_a, g_b, torch.abs(g_a - g_b), g_a * g_b], dim=1)
            global_feat = self.siamese_mlp(cat_feat)  # [B, 256]

        elif mode == 'single':
            feats_a = self._extract_features(input_a)
            fpn_outs = self.fpn([feats_a[1], feats_a[2], feats_a[3]])
            dense_map = self.dense_head(fpn_outs[0])
            global_feat = self._fpn_pool(fpn_outs, dense_map)

        # Optional auxiliary branches
        if self.use_diff_branch:
            diff_img = torch.abs(input_a - input_b)
            diff_feat = self.diff_encoder(diff_img)
            global_feat = torch.cat([global_feat, diff_feat], dim=1)

        if self.use_nr_quality_features:
            quality_stats = self.nr_quality_features(input_a, input_b)
            quality_feat = self.nr_quality_proj(quality_stats)
            global_feat = torch.cat([global_feat, quality_feat], dim=1)

        log_mse, confidence, ranking = self.global_head(global_feat)

        return {
            'dense_map': dense_map,
            'log_mse': log_mse,
            'confidence': confidence,
            'ranking': ranking,
            'features': fpn_outs,
        }

    def predict_psnr(self, input_a, input_b):
        """Convenience method for inference (unconditioned v1.0)."""
        out = self.forward(input_a, input_b)
        psnr = -4.34294 * out['log_mse']
        sigma = 4.34294 * torch.exp(0.5 * out['confidence'])
        return psnr, sigma, out['ranking']


class InputNorm(nn.Module):
    """Parameter-free per-channel mean recentering of the enhanced candidate E.

    Implements the pre-backbone normalization of the revised BlindPSNR model
    (Sec. II-B): E <- E - mu_E + m0 (m0 = 0.45), leaving the low-light input L
    unchanged. Wrapping DLESModel preserves exact checkpoint compatibility.
    """

    def __init__(self, base, mode='offset', m0=0.45, s0=0.2):
        super().__init__()
        if mode not in ('offset', 'affine'):
            raise ValueError(f'Unsupported InputNorm mode: {mode}')
        self.base = base
        self.mode = mode
        self.m0 = m0
        self.s0 = s0

    def normalize(self, enhanced):
        x = enhanced.float()
        x = x - x.mean(dim=(2, 3), keepdim=True)
        if self.mode == 'affine':
            x = x / (x.std(dim=(2, 3), keepdim=True) + 1e-4) * self.s0
        return (x + self.m0).to(enhanced.dtype)

    def forward(self, enhanced, low):
        return self.base(self.normalize(enhanced), low)

    def predict_content_error(self, enhanced, low):
        """Predict log content error s_S, content MSE R_hat = exp(s_S), and sigma (dB)."""
        out = self.forward(enhanced, low)
        log_r = out['log_mse']
        r_hat = torch.exp(log_r)
        sigma_db = (10.0 / float(torch.log(torch.tensor(10.0)))) * torch.exp(0.5 * out['confidence'])
        return log_r, r_hat, sigma_db


class InputNormNoLow(InputNorm):
    """Ablation without L: the recentered enhanced candidate replaces L."""

    def forward(self, enhanced, low):
        x = self.normalize(enhanced)
        return self.base(x, x)


def build_blindpsnr(pretrained=False, fusion_mode='cross_attn',
                    brightness_conditioned=True, no_lowlight_input=False,
                    input_norm_mode='offset', m0=0.45):
    """Build the revised brightness-conditioned BlindPSNR (v2.0) or unconditioned v1.0 model."""
    base = DLESModel(
        is_teacher=False,
        pretrained=pretrained,
        use_nr_quality_features=False,
        use_error_aware_pool=False,
        use_diff_branch=False,
        use_input_norm=False,
        fusion_mode=fusion_mode,
    )
    if not brightness_conditioned:
        return base
    wrapper = InputNormNoLow if no_lowlight_input else InputNorm
    return wrapper(base, mode=input_norm_mode, m0=m0)


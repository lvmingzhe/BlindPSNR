"""BlindPSNR: Dense Local-Error Student for No-Reference PSNR Prediction.

Architecture:
- ConvNeXt-Tiny backbone (shared for both inputs)
- Windowed cross-attention at stages 1, 2, 3 for feature fusion
- FPN decoder with dense error map head
- Error-aware global pooling + global log-MSE / confidence / ranking heads
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class WindowedCrossAttention(nn.Module):
    """Windowed cross-attention for spatially-aligned feature fusion."""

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
        B, C, H, W = query_feat.shape
        ws = self.window_size

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            query_feat = F.pad(query_feat, (0, pad_w, 0, pad_h))
            ref_feat = F.pad(ref_feat, (0, pad_w, 0, pad_h))
        Hp, Wp = query_feat.shape[2], query_feat.shape[3]

        q_conv = self.dw_conv_q(query_feat)
        kv_conv = self.dw_conv_kv(ref_feat)

        nH, nW = Hp // ws, Wp // ws
        q_win = q_conv.reshape(B, C, nH, ws, nW, ws).permute(0, 2, 4, 3, 5, 1)
        q_win = q_win.reshape(B * nH * nW, ws * ws, C)
        kv_win = kv_conv.reshape(B, C, nH, ws, nW, ws).permute(0, 2, 4, 3, 5, 1)
        kv_win = kv_win.reshape(B * nH * nW, ws * ws, C)

        q_win = self.norm_q(q_win)
        kv_win = self.norm_kv(kv_win)

        Q = self.q_proj(q_win).reshape(-1, ws * ws, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(kv_win).reshape(-1, ws * ws, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(kv_win).reshape(-1, ws * ws, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attended = (attn @ V).transpose(1, 2).reshape(-1, ws * ws, C)
        attended = self.out_proj(attended)

        attended = attended.reshape(B, nH, nW, ws, ws, C).permute(0, 5, 1, 3, 2, 4)
        attended = attended.reshape(B, C, Hp, Wp)

        if pad_h > 0 or pad_w > 0:
            attended = attended[:, :, :H, :W]
            query_feat = query_feat[:, :, :H, :W]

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
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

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
        return self.head(x)


class ErrorAwarePool(nn.Module):
    """Spatial attention pooling guided by dense error map prediction."""

    def __init__(self, feat_channels=128, dense_channels=1):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(feat_channels + dense_channels, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, feat, dense_map):
        if dense_map.shape[2:] != feat.shape[2:]:
            dense_map = F.interpolate(dense_map, size=feat.shape[2:],
                                      mode='bilinear', align_corners=False)
        attn_in = torch.cat([feat, dense_map], dim=1)
        attn_weights = self.attn(attn_in).sigmoid()
        pooled = (feat * attn_weights).sum(dim=(2, 3)) / (attn_weights.sum(dim=(2, 3)) + 1e-6)
        return pooled


class GlobalHead(nn.Module):
    """Global log-MSE, confidence (log-variance), and ranking heads."""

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
        if self.deep:
            h = self.trunk(x) + self.trunk_skip(x)
        else:
            h = x
        log_mse = self.log_mse_head(h).squeeze(-1)
        confidence = self.confidence_head(h).squeeze(-1)
        confidence = confidence.clamp(-6, 2)
        ranking = self.ranking_head(h).squeeze(-1)
        return log_mse, confidence, ranking


class DLESModel(nn.Module):
    """Dense Local-Error Student / Teacher base model.

    When is_teacher=True: takes (enhanced, gt) pair [FR mode].
    When is_teacher=False: takes (low_light, enhanced) pair [NR mode].
    """

    def __init__(self, is_teacher=False, pretrained=True, use_nr_quality_features=False,
                 use_error_aware_pool=False, use_diff_branch=False,
                 use_input_norm=False):
        super().__init__()
        self.is_teacher = is_teacher
        self.use_nr_quality_features = use_nr_quality_features and not is_teacher
        self.use_error_aware_pool = use_error_aware_pool and not is_teacher
        self.use_diff_branch = use_diff_branch and not is_teacher
        self.use_input_norm = use_input_norm

        if self.use_input_norm:
            self.input_norm = nn.InstanceNorm2d(3, affine=True)

        backbone = timm.create_model(
            'convnext_tiny',
            pretrained=pretrained,
            features_only=True,
        )

        self.backbone = backbone

        stage_dims = [96, 192, 384, 768]

        self.cross_attn_1 = WindowedCrossAttention(stage_dims[1], num_heads=4, window_size=8)
        self.cross_attn_2 = WindowedCrossAttention(stage_dims[2], num_heads=8, window_size=4)
        self.cross_attn_3 = WindowedCrossAttention(stage_dims[3], num_heads=8, window_size=2)

        self.fpn = FPNDecoder(
            in_channels_list=[stage_dims[1], stage_dims[2], stage_dims[3]],
            out_channels=128,
        )

        self.dense_head = DenseErrorHead(128)

        global_feat_dim = 0
        if self.use_error_aware_pool:
            self.eap_p1 = ErrorAwarePool(128, 1)
            self.eap_p3 = ErrorAwarePool(128, 1)
            self.gem_pool = None
            global_feat_dim += 256
        else:
            self.gem_pool = nn.AdaptiveAvgPool2d(1)
            global_feat_dim += 256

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
        if self.use_input_norm:
            x = self.input_norm(x)
        feats = self.backbone(x)
        return feats

    def forward(self, input_a, input_b):
        """
        For teacher: input_a=enhanced, input_b=gt
        For student: input_a=enhanced, input_b=low_light
        """
        feats_a = self._extract_features(input_a)
        feats_b = self._extract_features(input_b)

        fused_1 = self.cross_attn_1(feats_a[1], feats_b[1])
        fused_2 = self.cross_attn_2(feats_a[2], feats_b[2])
        fused_3 = self.cross_attn_3(feats_a[3], feats_b[3])

        fpn_outs = self.fpn([fused_1, fused_2, fused_3])

        dense_map = self.dense_head(fpn_outs[0])

        if self.use_error_aware_pool:
            g1 = self.eap_p1(fpn_outs[0], dense_map)
            g3 = self.eap_p3(fpn_outs[2], dense_map)
        else:
            g1 = self.gem_pool(fpn_outs[0]).flatten(1)
            g3 = self.gem_pool(fpn_outs[2]).flatten(1)
        global_feat = torch.cat([g1, g3], dim=1)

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
        """Convenience method for inference. Returns (psnr, sigma, ranking)."""
        out = self.forward(input_a, input_b)
        psnr = -4.34294 * out['log_mse']
        sigma = 4.34294 * torch.exp(0.5 * out['confidence'])
        return psnr, sigma, out['ranking']

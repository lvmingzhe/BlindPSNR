"""Dataset classes for BlindPSNR training and evaluation.

Handles paired (low-light, enhanced, GT) triplets with pre-computed PSNR
and mean-aligned content-error targets.
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from src.brightness import EPS, load_manifest


class NRPSNRDataset(Dataset):
    """Dataset for NR-PSNR training.

    Each sample is a triplet: (low_light, enhanced, gt) with a PSNR label.
    Labels are stored in a JSON manifest file.

    Manifest format:
    [
        {
            "scene": "bike",
            "image": "1.JPG",
            "low_path": "/path/to/low/1.JPG",
            "gt_path": "/path/to/high/1.JPG",
            "enhanced_path": "/path/to/enhanced/1.JPG",
            "method": "cidnet_gen",
            "params": {"gamma": 1.0, "alpha": 1.0, "alpha_s": 1.0},
            "psnr": 20.5,
            "ssim": 0.85,
            "log_mse": -4.72
        },
        ...
    ]
    """

    def __init__(self, manifest_path, crop_size=384, mode='train',
                 return_dense_target=True, pair_sampling=True,
                 pairs_per_scene=12, recompute_train_targets=False,
                 low_brightness_jitter=0.0,
                 synth_distribution_aug=0.0,
                 synth_aug_percentile_bias=0.34,
                 dataset_root=None):
        self.data = load_manifest(manifest_path)
        if dataset_root is not None:
            root_str = str(dataset_root).rstrip('/')
            for item in self.data:
                for k in ('low_path', 'gt_path', 'enhanced_path'):
                    if k in item and '{DATASET_ROOT}' in item[k]:
                        item[k] = item[k].replace('{DATASET_ROOT}', root_str)

        self.crop_size = crop_size
        self.mode = mode
        self.return_dense_target = return_dense_target
        self.pair_sampling = pair_sampling
        self.pairs_per_scene = pairs_per_scene
        self.recompute_train_targets = recompute_train_targets
        self.low_brightness_jitter = low_brightness_jitter
        self.synth_distribution_aug = synth_distribution_aug
        self.synth_aug_percentile_bias = synth_aug_percentile_bias

        # Group by scene+image for pair sampling
        self.scene_groups = {}
        for i, item in enumerate(self.data):
            key = f"{item['scene']}_{item['image']}"
            if key not in self.scene_groups:
                self.scene_groups[key] = []
            self.scene_groups[key].append(i)

        self.scene_keys = list(self.scene_groups.keys())

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        if self.pair_sampling and self.mode == 'train':
            return len(self.scene_keys) * self.pairs_per_scene
        return len(self.data)

    def _load_image(self, path):
        img = Image.open(path).convert('RGB')
        return self.to_tensor(img)  # [3, H, W] in [0, 1]

    def _random_crop(self, *imgs):
        """Apply same random crop to all images."""
        _, h, w = imgs[0].shape
        if h < self.crop_size or w < self.crop_size:
            # Resize if too small
            scale = max(self.crop_size / h, self.crop_size / w) * 1.1
            new_h, new_w = int(h * scale), int(w * scale)
            imgs = [torch.nn.functional.interpolate(
                img.unsqueeze(0), size=(new_h, new_w), mode='bilinear',
                align_corners=False).squeeze(0) for img in imgs]
            _, h, w = imgs[0].shape

        top = random.randint(0, h - self.crop_size)
        left = random.randint(0, w - self.crop_size)
        return [img[:, top:top+self.crop_size, left:left+self.crop_size]
                for img in imgs]

    def _augment(self, *imgs):
        """Geometry-only augmentation (flip, transpose)."""
        if random.random() > 0.5:
            imgs = [torch.flip(img, [2]) for img in imgs]  # h-flip
        if random.random() > 0.5:
            imgs = [torch.flip(img, [1]) for img in imgs]  # v-flip
        if random.random() > 0.5:
            imgs = [img.permute(0, 2, 1) for img in imgs]  # transpose
        return imgs

    def _brightness_jitter_low(self, low, enhanced):
        """Brightness augmentation for the low-light reference image.

        Two independent augmentations applied sequentially:

        1. **Brightness equalization** (p=equalize_prob): rescale low so its
           mean matches enhanced.  This breaks the spurious correlation
           "large |enh − low| → high quality" that holds for truly dark
           scenes but inverts for bright scenes.

        2. **Random jitter** (p=0.5, controlled by low_brightness_jitter):
           log-uniform random scale.  Expands the brightness range the
           model has seen.
        """
        # Equalization: make low same brightness as enhanced
        if self.low_brightness_jitter > 1.0 and random.random() < 0.3:
            low_mean = low.mean()
            enh_mean = enhanced.mean()
            if low_mean > 1e-4 and enh_mean > 1e-4:
                scale = float(enh_mean / low_mean)
                low = (low * scale).clamp(0, 1)

        # Random jitter
        if self.low_brightness_jitter > 1.0 and random.random() < 0.5:
            log_j = np.log(self.low_brightness_jitter)
            scale = float(np.exp(random.uniform(-log_j, log_j)))
            low = (low * scale).clamp(0, 1)

        return low

    def _synth_distribution_augment(self, enhanced):
        """Apply synthetic distribution-shift augmentation to enhanced image.

        Simulates MSR-like percentile normalization and other destructive
        normalizations so the model learns that 'bright and contrasty'
        does not always mean high PSNR.

        Uses weighted type selection (percentile_bias controls how often
        MSR-like percentile normalization is chosen) and random strength
        blending to avoid an augmentation gap between training and test.
        """
        # Weighted type selection: percentile_bias controls MSR-like aug share
        p_pct = self.synth_aug_percentile_bias
        p_rest = (1.0 - p_pct) / 2.0
        aug_type = random.choices(
            ['percentile', 'histeq', 'channel_norm'],
            weights=[p_pct, p_rest, p_rest],
        )[0]

        original = enhanced.clone()

        if aug_type == 'percentile':
            # Percentile normalization per channel (like MSR's post-processing)
            lo_pct = random.uniform(0.5, 3.0)
            hi_pct = 100.0 - random.uniform(0.5, 3.0)
            for c in range(3):
                ch = enhanced[c]
                lo = torch.quantile(ch, lo_pct / 100.0)
                hi = torch.quantile(ch, hi_pct / 100.0)
                if hi - lo < 1e-6:
                    hi = lo + 1e-3
                enhanced[c] = (ch - lo) / (hi - lo)
            enhanced = enhanced.clamp(0, 1)

        elif aug_type == 'histeq':
            # Approximate histogram equalization via rank-based mapping
            for c in range(3):
                ch = enhanced[c]
                flat = ch.flatten()
                ranks = flat.argsort().argsort().float() / max(flat.numel() - 1, 1)
                enhanced[c] = ranks.view(ch.shape)

        elif aug_type == 'channel_norm':
            # Independent channel standardization + sigmoid squash
            for c in range(3):
                ch = enhanced[c]
                mu = ch.mean()
                std = ch.std() + 1e-6
                enhanced[c] = torch.sigmoid((ch - mu) / std * random.uniform(1.0, 3.0))

        # Random strength blending: mix augmented with original to create
        # a continuum of distribution shifts, not just full-strength.
        strength = random.uniform(0.3, 1.0)
        enhanced = strength * enhanced + (1.0 - strength) * original

        return enhanced

    def _compute_dense_target(self, enhanced, gt, pool_size=8):
        """Compute dense local log-MSE map at 1/pool_size resolution."""
        # Pixel-wise squared error
        e = ((enhanced - gt) ** 2).mean(dim=0, keepdim=True)  # [1, H, W]
        # Average pool to 1/8 resolution
        e_pooled = torch.nn.functional.avg_pool2d(
            e.unsqueeze(0), kernel_size=pool_size, stride=pool_size
        ).squeeze(0)  # [1, H/8, W/8]
        # Log transform
        d = torch.log(e_pooled + 1e-6)
        return d  # [1, H/8, W/8]

    def _compute_global_targets(self, enhanced, gt, border_crop=8, eps=1e-6):
        """Compute crop-aligned global log-MSE / PSNR for training supervision."""
        if (border_crop > 0 and enhanced.shape[1] > 2 * border_crop and
                enhanced.shape[2] > 2 * border_crop):
            enhanced = enhanced[:, border_crop:-border_crop, border_crop:-border_crop]
            gt = gt[:, border_crop:-border_crop, border_crop:-border_crop]

        mse = ((enhanced - gt) ** 2).mean().clamp_min(eps)
        log_mse = torch.log(mse)
        psnr = torch.tensor(-10.0 / np.log(10.0), dtype=torch.float32) * log_mse
        return log_mse.to(torch.float32), psnr.to(torch.float32)

    def __getitem__(self, idx):
        if self.pair_sampling and self.mode == 'train':
            # Sample a scene, then pick a candidate
            scene_idx = idx // self.pairs_per_scene
            scene_key = self.scene_keys[scene_idx % len(self.scene_keys)]
            candidates = self.scene_groups[scene_key]
            data_idx = random.choice(candidates)
        else:
            data_idx = idx

        item = self.data[data_idx]

        low = self._load_image(item['low_path'])
        enhanced = self._load_image(item['enhanced_path'])
        gt = self._load_image(item['gt_path'])

        # Crop and augment
        synth_aug_applied = False
        if self.mode == 'train':
            low, enhanced, gt = self._random_crop(low, enhanced, gt)
            low, enhanced, gt = self._augment(low, enhanced, gt)
            low = self._brightness_jitter_low(low, enhanced)
            # Synthetic distribution shift augmentation
            if self.synth_distribution_aug > 0 and random.random() < self.synth_distribution_aug:
                enhanced = self._synth_distribution_augment(enhanced.clone())
                synth_aug_applied = True
        else:
            # Resize to crop_size for consistent batch dimensions across scenes
            _, h, w = low.shape
            if h != self.crop_size or w != self.crop_size:
                size = (self.crop_size, self.crop_size)
                low = torch.nn.functional.interpolate(
                    low.unsqueeze(0), size=size, mode='bilinear', align_corners=False).squeeze(0)
                enhanced = torch.nn.functional.interpolate(
                    enhanced.unsqueeze(0), size=size, mode='bilinear', align_corners=False).squeeze(0)
                gt = torch.nn.functional.interpolate(
                    gt.unsqueeze(0), size=size, mode='bilinear', align_corners=False).squeeze(0)

        # Global targets: recompute after random crop so the score matches
        # the actual student input/teacher supervision seen in training.
        # Always recompute when synth augmentation was applied (enhanced changed).
        if self.mode == 'train' and (self.recompute_train_targets or synth_aug_applied):
            log_mse, psnr = self._compute_global_targets(enhanced, gt)
        else:
            log_mse = torch.tensor(item['log_mse'], dtype=torch.float32)
            psnr = torch.tensor(item['psnr'], dtype=torch.float32)

        result = {
            'low': low,
            'enhanced': enhanced,
            'gt': gt,
            'log_mse': log_mse,
            'psnr': psnr,
            'scene': item['scene'],
            'image': item['image'],
            'method': item['method'],
            'domain': item.get('domain', 'unknown'),
        }

        if self.return_dense_target:
            # Recompute dense target when synth aug changed the enhanced image
            dense_target = self._compute_dense_target(enhanced, gt)
            result['dense_target'] = dense_target

        return result


class NRPSNRPairDataset(Dataset):
    """Dataset that yields pairs from the same scene for ranking loss.

    Returns batches of (sample_i, sample_j, psnr_gap, label).
    """

    def __init__(self, manifest_path, crop_size=384,
                 pairs_per_scene=12, min_gap=0.2):
        with open(manifest_path, 'r') as f:
            self.data = json.load(f)

        self.crop_size = crop_size
        self.pairs_per_scene = pairs_per_scene
        self.min_gap = min_gap

        # Group by scene+image
        self.scene_groups = {}
        for i, item in enumerate(self.data):
            key = f"{item['scene']}_{item['image']}"
            if key not in self.scene_groups:
                self.scene_groups[key] = []
            self.scene_groups[key].append(i)

        # Filter scenes with enough candidates
        self.scene_keys = [k for k, v in self.scene_groups.items() if len(v) >= 2]
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.scene_keys) * self.pairs_per_scene

    def _load_image(self, path):
        img = Image.open(path).convert('RGB')
        return self.to_tensor(img)

    def __getitem__(self, idx):
        scene_idx = idx // self.pairs_per_scene
        scene_key = self.scene_keys[scene_idx % len(self.scene_keys)]
        candidates = self.scene_groups[scene_key]

        # Sample a pair
        i_idx, j_idx = random.sample(candidates, 2)
        item_i = self.data[i_idx]
        item_j = self.data[j_idx]

        psnr_i = item_i['psnr']
        psnr_j = item_j['psnr']
        gap = abs(psnr_i - psnr_j)

        # Label: +1 if i is better, -1 otherwise
        label = 1.0 if psnr_i > psnr_j else -1.0
        weight = min(gap / 2.0, 1.0) if gap >= self.min_gap else 0.0

        return {
            'idx_i': i_idx,
            'idx_j': j_idx,
            'psnr_i': torch.tensor(psnr_i, dtype=torch.float32),
            'psnr_j': torch.tensor(psnr_j, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.float32),
            'weight': torch.tensor(weight, dtype=torch.float32),
        }


class SceneGroupSampler(torch.utils.data.Sampler):
    """Sampler that groups candidates from the same scene+image into batches.

    Each scene batch is method-balanced when possible:
    - at least one baseline method
    - at least one cidnet_gen candidate
    - at least one cidnet_sice candidate
    """

    def __init__(self, dataset, scenes_per_batch=8, candidates_per_scene=4,
                 balance_methods=False, balance_domains=False,
                 domain_weights=None):
        self.dataset = dataset
        self.scenes_per_batch = scenes_per_batch
        self.candidates_per_scene = candidates_per_scene
        self.batch_size = scenes_per_batch * candidates_per_scene
        self.balance_methods = balance_methods
        self.balance_domains = balance_domains
        self.domain_weights = domain_weights

        self.scene_keys = list(dataset.scene_groups.keys())
        self.domain_scene_keys = {}
        for scene_key, indices in dataset.scene_groups.items():
            domain = dataset.data[indices[0]].get('domain', 'unknown')
            self.domain_scene_keys.setdefault(domain, []).append(scene_key)
        self.scene_method_groups = {}
        for scene_key, indices in dataset.scene_groups.items():
            method_groups = {
                'non_cidnet': [],
                'cidnet_gen': [],
                'cidnet_sice': [],
            }
            for idx in indices:
                method = dataset.data[idx]['method']
                if method == 'cidnet_gen':
                    method_groups['cidnet_gen'].append(idx)
                elif method == 'cidnet_sice':
                    method_groups['cidnet_sice'].append(idx)
                else:
                    method_groups['non_cidnet'].append(idx)
            self.scene_method_groups[scene_key] = method_groups

    @staticmethod
    def _sample_without_replacement(candidates, k, used=None):
        if used is None:
            used = set()
        pool = [idx for idx in candidates if idx not in used]
        if len(pool) >= k:
            return random.sample(pool, k)
        if not pool:
            pool = list(candidates)
        sampled = list(pool)
        if len(sampled) < k:
            sampled.extend(random.choices(pool, k=k - len(sampled)))
        return sampled[:k]

    def _sample_scene_candidates(self, scene_key):
        method_groups = self.scene_method_groups[scene_key]
        all_candidates = self.dataset.scene_groups[scene_key]

        if not self.balance_methods:
            return self._sample_without_replacement(all_candidates, self.candidates_per_scene)

        has_all = all(method_groups[cat] for cat in ('non_cidnet', 'cidnet_gen', 'cidnet_sice'))
        if self.candidates_per_scene < 3 or not has_all:
            return self._sample_without_replacement(all_candidates, self.candidates_per_scene)

        selected = []
        used = set()

        # Guarantee at least one from each category
        for category in ('non_cidnet', 'cidnet_gen', 'cidnet_sice'):
            idx = self._sample_without_replacement(method_groups[category], 1, used=used)[0]
            selected.append(idx)
            used.add(idx)

        # Fill remaining: heavily favor non-CIDNet to compensate for data imbalance
        # Target ~50% non-CIDNet in each batch for cross-method ranking pairs
        n_remaining = self.candidates_per_scene - len(selected)
        n_non_cidnet = max(1, n_remaining // 2)
        n_cidnet = n_remaining - n_non_cidnet

        # Sample more non-CIDNet (with replacement if needed)
        non_cidnet_extra = self._sample_without_replacement(
            method_groups['non_cidnet'], n_non_cidnet, used=used)
        selected.extend(non_cidnet_extra)
        used.update(non_cidnet_extra)

        # Fill rest from CIDNet
        cidnet_pool = method_groups['cidnet_gen'] + method_groups['cidnet_sice']
        cidnet_extra = self._sample_without_replacement(cidnet_pool, n_cidnet, used=used)
        selected.extend(cidnet_extra)

        random.shuffle(selected)
        return selected

    def __iter__(self):
        if self.balance_domains and len(self.domain_scene_keys) > 1:
            pools = {d: list(keys) for d, keys in self.domain_scene_keys.items()}
            for keys in pools.values():
                random.shuffle(keys)
            if self.domain_weights:
                # Weighted domain sampling: draw domains proportional to weights
                domains = list(pools.keys())
                weights = [self.domain_weights.get(d, 1.0) for d in domains]
                total_w = sum(weights)
                weights = [w / total_w for w in weights]
                total_groups = sum(len(v) for v in pools.values())
                scene_keys = []
                for _ in range(total_groups):
                    active = [(d, w) for d, w in zip(domains, weights) if pools[d]]
                    if not active:
                        break
                    ad, aw = zip(*active)
                    aw_norm = [w / sum(aw) for w in aw]
                    chosen = random.choices(ad, weights=aw_norm, k=1)[0]
                    scene_keys.append(pools[chosen].pop())
            else:
                scene_keys = []
                while any(pools.values()):
                    active_domains = [d for d, keys in pools.items() if keys]
                    random.shuffle(active_domains)
                    for domain in active_domains:
                        scene_keys.append(pools[domain].pop())
        else:
            scene_keys = list(self.scene_keys)
            random.shuffle(scene_keys)

        for i in range(0, len(scene_keys), self.scenes_per_batch):
            batch_scenes = scene_keys[i:i+self.scenes_per_batch]
            indices = []
            for scene_key in batch_scenes:
                indices.extend(self._sample_scene_candidates(scene_key))
            yield indices

    def __len__(self):
        return (len(self.scene_keys) + self.scenes_per_batch - 1) // self.scenes_per_batch


class ContentErrorDataset(NRPSNRDataset):
    """Dataset for brightness-conditioned BlindPSNR v2.0 training.

    Attaches per-row precomputed full-image log content-error targets
    r_target = ln max(R, 1e-6) (used by L_reg) and content PSNR
    rho = -10 log10 max(R, 1e-6) (used to form ranking pairs for L_rank).
    """

    def __init__(self, *args, stats=None, eps=EPS, **kwargs):
        kwargs['pair_sampling'] = False
        super().__init__(*args, **kwargs)
        if stats is None:
            raise ValueError('ContentErrorDataset requires precomputed stats (.npz dict with key "r")')
        labels = np.array([d['psnr'] for d in self.data], dtype=np.float64)
        if len(stats['label']) != len(self.data) or not np.allclose(stats['label'], labels, atol=1e-4):
            raise ValueError('Precomputed stats rows are misaligned with the manifest')
        r_vals = np.maximum(np.asarray(stats['r'], dtype=np.float64), eps)
        self.r_target = np.log(r_vals).astype(np.float32)
        self.rho = (-10.0 * np.log10(r_vals)).astype(np.float64)

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        out['r_target'] = torch.tensor(self.r_target[idx])
        out['rho'] = torch.tensor(self.rho[idx])
        return out


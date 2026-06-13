"""Dataset classes for BlindPSNR training and evaluation.

Handles paired (low-light, enhanced, GT) triplets with pre-computed PSNR labels.
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class NRPSNRDataset(Dataset):
    """Dataset for NR-PSNR training.

    Each sample is a triplet: (low_light, enhanced, gt) with a PSNR label.

    Manifest format (JSON list):
        [
            {
                "scene": "bike",
                "image": "1.JPG",
                "low_path": "/path/to/low/1.JPG",
                "gt_path": "/path/to/high/1.JPG",
                "enhanced_path": "/path/to/enhanced/1.JPG",
                "method": "cidnet_gen",
                "params": {"gamma": 1.0},
                "psnr": 20.5,
                "ssim": 0.85,
                "log_mse": -4.72
            },
            ...
        ]
    """

    def __init__(self, manifest_path, crop_size=384, mode='train',
                 return_dense_target=True, pair_sampling=True,
                 pairs_per_scene=12, recompute_train_targets=False):
        with open(manifest_path, 'r') as f:
            self.data = json.load(f)

        self.crop_size = crop_size
        self.mode = mode
        self.return_dense_target = return_dense_target
        self.pair_sampling = pair_sampling
        self.pairs_per_scene = pairs_per_scene
        self.recompute_train_targets = recompute_train_targets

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
        return self.to_tensor(img)

    def _random_crop(self, *imgs):
        _, h, w = imgs[0].shape
        if h < self.crop_size or w < self.crop_size:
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
        if random.random() > 0.5:
            imgs = [torch.flip(img, [2]) for img in imgs]
        if random.random() > 0.5:
            imgs = [torch.flip(img, [1]) for img in imgs]
        if random.random() > 0.5:
            imgs = [img.permute(0, 2, 1) for img in imgs]
        return imgs

    def _compute_dense_target(self, enhanced, gt, pool_size=8):
        e = ((enhanced - gt) ** 2).mean(dim=0, keepdim=True)
        e_pooled = torch.nn.functional.avg_pool2d(
            e.unsqueeze(0), kernel_size=pool_size, stride=pool_size
        ).squeeze(0)
        d = torch.log(e_pooled + 1e-6)
        return d

    def _compute_global_targets(self, enhanced, gt, border_crop=8, eps=1e-10):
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

        if self.mode == 'train':
            low, enhanced, gt = self._random_crop(low, enhanced, gt)
            low, enhanced, gt = self._augment(low, enhanced, gt)
        else:
            _, h, w = low.shape
            if h != self.crop_size or w != self.crop_size:
                size = (self.crop_size, self.crop_size)
                low = torch.nn.functional.interpolate(
                    low.unsqueeze(0), size=size, mode='bilinear', align_corners=False).squeeze(0)
                enhanced = torch.nn.functional.interpolate(
                    enhanced.unsqueeze(0), size=size, mode='bilinear', align_corners=False).squeeze(0)
                gt = torch.nn.functional.interpolate(
                    gt.unsqueeze(0), size=size, mode='bilinear', align_corners=False).squeeze(0)

        if self.mode == 'train' and self.recompute_train_targets:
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
        }

        if self.return_dense_target:
            dense_target = self._compute_dense_target(enhanced, gt)
            result['dense_target'] = dense_target

        return result


class SceneGroupSampler(torch.utils.data.Sampler):
    """Sampler that groups candidates from the same scene into batches."""

    def __init__(self, dataset, scenes_per_batch=8, candidates_per_scene=4):
        self.dataset = dataset
        self.scenes_per_batch = scenes_per_batch
        self.candidates_per_scene = candidates_per_scene
        self.batch_size = scenes_per_batch * candidates_per_scene
        self.scene_keys = list(dataset.scene_groups.keys())

    def __iter__(self):
        random.shuffle(self.scene_keys)
        for i in range(0, len(self.scene_keys), self.scenes_per_batch):
            batch_scenes = self.scene_keys[i:i+self.scenes_per_batch]
            indices = []
            for scene_key in batch_scenes:
                candidates = self.dataset.scene_groups[scene_key]
                if len(candidates) >= self.candidates_per_scene:
                    indices.extend(random.sample(candidates, self.candidates_per_scene))
                else:
                    sampled = list(candidates)
                    sampled.extend(random.choices(candidates, k=self.candidates_per_scene - len(sampled)))
                    indices.extend(sampled)
            yield indices

    def __len__(self):
        return (len(self.scene_keys) + self.scenes_per_batch - 1) // self.scenes_per_batch

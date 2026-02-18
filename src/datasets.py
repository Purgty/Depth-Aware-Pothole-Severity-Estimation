"""
PyTorch Dataset classes for NYU-Depth v2 and POTHRGBD.
"""

import random
from typing import List, Optional, Tuple
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from .data_utils import load_rgb, load_depth, load_mask_from_yolo, load_nyu_pairs, index_pothrgbd
from .geometry import compute_concavity


# ── NYU Concavity Dataset ─────────────────────────────────────────────────────

class NYUConcavityDataset(Dataset):
    """NYU-Depth v2 dataset that generates concavity supervision from depth.

    Each sample is an (rgb, concavity_gt) pair where *concavity_gt* is a
    soft binary map indicating the top-10 % concave regions.
    """

    def __init__(
        self,
        csv_file: str,
        root_dir: str,
        depth_scale: float = 0.001,
        max_samples: int = 1000,
        sigma: float = 2.0,
    ):
        self.pairs = load_nyu_pairs(csv_file, root_dir, max_items=max_samples)
        self.depth_scale = depth_scale
        self.sigma = sigma

    def __len__(self) -> int:
        return len(self.pairs)

    def _concavity_gt(self, depth: np.ndarray) -> np.ndarray:
        depth_s = ndi.gaussian_filter(depth, sigma=self.sigma)
        lap = ndi.laplace(depth_s)
        valid = depth_s > 0
        concavity = np.zeros_like(depth_s, dtype=np.float32)
        if valid.sum() > 0:
            thresh = np.percentile(-lap[valid], 90)
            concavity[(-lap > thresh) & valid] = 1.0
        return concavity

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb_path, depth_path = self.pairs[idx]

        rgb = load_rgb(rgb_path)
        depth = load_depth(depth_path, scale=self.depth_scale)
        concavity_gt = self._concavity_gt(depth)

        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        conc_t = torch.from_numpy(concavity_gt).unsqueeze(0)
        return rgb_t, conc_t


# ── POTHRGBD Basin Dataset ────────────────────────────────────────────────────

class POTHRGBDBasinDataset(Dataset):
    """POTHRGBD dataset that computes percentile-based basin ground truth.

    Each sample is an (rgb, basin_gt, mask) tuple.

    Args:
        root_dir: POTHRGBD root (contains ``images/``, ``depths/``, ``labels/``).
        depth_scale: Scalar applied to raw depth values.
        max_samples: Maximum number of samples to load.
        basin_percentile: Deepest *n* % of valid pixels are labelled as basin.
        smooth_sigma: Gaussian sigma applied before basin thresholding.
        train_hw: (H, W) to resize all inputs to.
    """

    def __init__(
        self,
        root_dir: str,
        depth_scale: float = 1.0,
        max_samples: int = 1000,
        basin_percentile: int = 10,
        smooth_sigma: float = 1.0,
        train_hw: Tuple[int, int] = (320, 320),
    ):
        self.index = index_pothrgbd(root_dir)
        self.keys = list(self.index.keys())
        random.shuffle(self.keys)
        self.keys = self.keys[:max_samples]

        self.depth_scale = depth_scale
        self.basin_percentile = basin_percentile
        self.sigma = smooth_sigma
        self.train_h, self.train_w = train_hw

    def __len__(self) -> int:
        return len(self.keys)

    def _basin_gt(self, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
        depth_s = ndi.gaussian_filter(depth, sigma=self.sigma)
        valid = (mask > 0) & (depth_s > 0)
        basin = np.zeros_like(depth_s, dtype=np.float32)
        if valid.sum() > 0:
            thresh = np.percentile(depth_s[valid], self.basin_percentile)
            basin[(depth_s <= thresh) & valid] = 1.0
        return basin

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.index[self.keys[idx]]

        rgb = load_rgb(sample["image"])
        depth = load_depth(sample["depth"], self.depth_scale)
        mask_rgb = load_mask_from_yolo(sample["label"], rgb.shape)

        H, W = self.train_h, self.train_w
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask_rgb.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

        basin_gt = self._basin_gt(depth, mask)

        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        basin_t = torch.from_numpy(basin_gt).unsqueeze(0)
        mask_t = torch.from_numpy(mask).unsqueeze(0)

        return rgb_t, basin_t, mask_t

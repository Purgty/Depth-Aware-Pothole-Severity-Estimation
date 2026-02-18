"""
Depth normalization and visualization utilities.
"""

import cv2
import numpy as np


def normalize_depth_global(depth: np.ndarray) -> np.ndarray:
    """Global min-max normalization (for visualization)."""
    d = depth.copy().astype(np.float32)
    d[d <= 0] = np.nan
    d = (d - np.nanmin(d)) / (np.nanmax(d) - np.nanmin(d) + 1e-6)
    return d


def normalize_depth_percentile(
    depth: np.ndarray, low: int = 5, high: int = 95
) -> np.ndarray:
    """Percentile-clipped and inverted normalization.

    Closer objects appear brighter.  Recommended for POTHRGBD visualization.
    """
    d = depth.copy().astype(np.float32)
    d[d <= 0] = np.nan
    lo, hi = np.nanpercentile(d, [low, high])
    d = np.clip(d, lo, hi)
    d = (d - lo) / (hi - lo + 1e-6)
    return 1.0 - d  # invert: closer = brighter


def normalize_pothrgbd_depth(depth_mm: np.ndarray) -> np.ndarray:
    """Metric-preserving normalization for POTHRGBD training.

    Clips outliers, converts to metres, then applies local contrast
    normalisation while keeping the metric scale.
    """
    depth_mm = np.clip(depth_mm, 100, 3000)
    depth = depth_mm / 1000.0  # → metres

    valid = depth > 0
    if valid.sum() < 10:
        return depth

    mean = depth[valid].mean()
    std = depth[valid].std() + 1e-6

    depth = (depth - mean) / std
    return depth * 0.5 + mean  # rescale to preserve metric meaning


def enhance_local_contrast(depth_norm: np.ndarray) -> np.ndarray:
    """Histogram equalisation for enhanced local contrast."""
    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    return cv2.equalizeHist(depth_uint8) / 255.0

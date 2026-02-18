"""
Concavity detection, basin computation, and ranking utilities.
"""

from typing import Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi


# ── Concavity ──────────────────────────────────────────────────────────────────

def compute_concavity(depth: np.ndarray, sigma: float) -> np.ndarray:
    """Compute a binary concavity basin mask via Laplacian-of-Gaussian.

    The top 10 % of negative Laplacian responses are returned as basin pixels.

    Args:
        depth: Metric depth map (H, W).
        sigma: Standard deviation for Gaussian pre-smoothing.

    Returns:
        Binary mask (H, W, uint8) where 1 = concave basin pixel.
    """
    depth_s = ndi.gaussian_filter(depth, sigma=sigma)
    lap = ndi.laplace(depth_s)

    valid = depth_s > 0
    if valid.sum() == 0:
        return np.zeros_like(depth, dtype=np.uint8)

    thresh = np.percentile(-lap[valid], 90)
    basin = ((-lap) > thresh) & valid
    return basin.astype(np.uint8)


# ── Basin geometry ─────────────────────────────────────────────────────────────

def resize_mask_to_depth(mask: np.ndarray, depth_shape: Tuple[int, int]) -> np.ndarray:
    """Resize a binary mask to *depth_shape* using nearest-neighbour interpolation."""
    return cv2.resize(
        mask.astype(np.uint8),
        (depth_shape[1], depth_shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )


def deepest_point(depth: np.ndarray, mask: np.ndarray) -> Optional[Tuple[int, int]]:
    """Return (row, col) of the minimum depth value inside *mask*.

    Returns ``None`` if no valid pixel exists.
    """
    valid = (mask > 0) & (depth > 0)
    if valid.sum() == 0:
        return None
    masked = np.where(valid, depth, np.inf)
    return np.unravel_index(np.argmin(masked), depth.shape)


# ── Ranking utilities ──────────────────────────────────────────────────────────

def extract_boundary(mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Extract a boundary ring of *width* pixels from a binary mask."""
    if mask.ndim != 2:
        raise ValueError("extract_boundary expects a 2-D mask")
    kernel = np.ones((width, width), np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel)
    return mask.astype(np.uint8) - eroded


def sample_pixels(
    binary_map: np.ndarray, num_samples: int = 100
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Randomly sample pixel coordinates from non-zero entries of *binary_map*.

    Returns:
        ``(ys, xs)`` arrays, or ``None`` if the map is empty.
    """
    ys, xs = np.where(binary_map > 0)
    if len(ys) == 0:
        return None
    idx = np.random.choice(len(ys), min(num_samples, len(ys)), replace=False)
    return ys[idx], xs[idx]

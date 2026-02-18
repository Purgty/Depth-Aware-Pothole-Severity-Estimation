"""
Data loading and indexing utilities for NYU-Depth v2 and POTHRGBD datasets.
"""

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ── Generic loaders ─────────────────────────────────────────────────────────

def load_rgb(path) -> np.ndarray:
    """Load an RGB image from *path*."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"RGB image not found: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_depth(path, scale: float = 1.0) -> np.ndarray:
    """Load a depth map from a .npy or image file and apply *scale*."""
    if str(path).endswith(".npy"):
        depth = np.load(path)
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if depth is None:
        raise FileNotFoundError(f"Depth file not found: {path}")

    depth = depth.astype(np.float32) * scale
    depth[~np.isfinite(depth)] = 0.0
    return depth


def load_mask_from_yolo(txt_path, img_shape: Tuple[int, int]) -> np.ndarray:
    """Convert a YOLO polygon label file to a binary mask.

    Args:
        txt_path: Path to .txt YOLO label file.
        img_shape: (H, W) of the corresponding image.

    Returns:
        Binary mask (H, W) with values 0/1.
    """
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= w
            coords[:, 1] *= h
            cv2.fillPoly(mask, [coords.astype(np.int32)], 1)

    return mask


# ── NYU-Depth v2 ─────────────────────────────────────────────────────────────

def load_nyu_pairs(
    csv_file: str,
    root_dir: str,
    max_items: int = 300,
) -> List[Tuple[Path, Path]]:
    """Load (rgb_path, depth_path) pairs from the NYU-Depth v2 CSV.

    CSV row format: ``rgb_relative_path, depth_relative_path``
    """
    root_dir = Path(root_dir)
    pairs = []

    with open(csv_file, newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i >= max_items:
                break
            if len(row) != 2:
                raise ValueError(f"Invalid NYU CSV format at row {i}: {row}")
            pairs.append((root_dir / row[0].strip(), root_dir / row[1].strip()))

    if not pairs:
        raise RuntimeError("No NYU pairs loaded – check csv_file and root_dir.")

    return pairs


# ── POTHRGBD ──────────────────────────────────────────────────────────────────

def extract_base_id(filename: str) -> Optional[str]:
    """Extract the timestamp-based ID from Roboflow-style filenames.

    Examples::

        20250227_135438_depth.npy             → 20250227_135438
        20250227_135438_color_png.rf.xxx.jpg  → 20250227_135438
    """
    match = re.match(r"(\d+_\d+)", filename)
    return match.group(1) if match else None


def index_pothrgbd(root_dir: str) -> Dict[str, Dict[str, Path]]:
    """Build a lookup of ``base_id → {image, depth, label}`` for POTHRGBD.

    Args:
        root_dir: Root folder containing ``images/``, ``depths/``, ``labels/``.

    Returns:
        Dictionary mapping each base ID to a dict of available file paths.
    """
    root = Path(root_dir)
    index: Dict[str, Dict[str, Path]] = {}

    for d in (root / "depths").glob("*.npy"):
        base = extract_base_id(d.name)
        if base:
            index.setdefault(base, {})["depth"] = d

    for img in (root / "images").glob("*.jpg"):
        base = extract_base_id(img.name)
        if base:
            index.setdefault(base, {})["image"] = img

    for lbl in (root / "labels").glob("*.txt"):
        base = extract_base_id(lbl.name)
        if base:
            index.setdefault(base, {})["label"] = lbl

    return index

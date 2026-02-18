"""
Dataset audit and visualization utilities.

Scripts:
    audit_depth()          – depth quality histograms for NYU and POTHRGBD
    visualize_basins()     – basin/concavity overlays
    analyze_stability()    – deepest-point stability across sigma values
    visualize_overview()   – Figure D1: random sample grid across all datasets
"""

import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np

from config.config import DATASETS
from src.data_utils import (
    index_pothrgbd,
    load_depth,
    load_mask_from_yolo,
    load_nyu_pairs,
    load_rgb,
)
from src.depth_utils import normalize_depth_percentile
from src.geometry import compute_concavity, deepest_point, resize_mask_to_depth


# ── Depth quality audit ───────────────────────────────────────────────────────

def audit_depth():
    """Print and plot depth-validity statistics for NYU and POTHRGBD."""

    # NYU
    cfg = DATASETS["NYU"]
    pairs = load_nyu_pairs(cfg["csv_file"], cfg["root_dir"], max_items=10_000)
    ratios = [(load_depth(dp, cfg["depth_scale"]) <= 0).mean() for _, dp in pairs]
    ratios = np.array(ratios)
    print("\n[NYU-Depth v2]")
    print(f"  Pairs audited        : {len(ratios)}")
    print(f"  Mean invalid ratio   : {ratios.mean():.3f}")
    print(f"  Max  invalid ratio   : {ratios.max():.3f}")

    # POTHRGBD
    cfg = DATASETS["POTHRGBD"]
    index = index_pothrgbd(cfg["root_dir"])
    poth_ratios = []
    for _, sample in list(index.items())[:300]:
        if "depth" not in sample:
            continue
        poth_ratios.append((load_depth(sample["depth"], cfg["depth_scale"]) <= 0).mean())
    poth_ratios = np.array(poth_ratios)
    print("\n[POTHRGBD]")
    print(f"  Samples audited      : {len(poth_ratios)}")
    print(f"  Mean invalid ratio   : {poth_ratios.mean():.3f}")
    print(f"  Max  invalid ratio   : {poth_ratios.max():.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].hist(ratios, bins=40)
    axs[0].set_title("NYU – Invalid depth fraction")
    axs[1].hist(poth_ratios, bins=40)
    axs[1].set_title("POTHRGBD – Invalid depth fraction")
    plt.tight_layout()
    plt.savefig("fig_depth_audit.png", dpi=150)
    plt.show()


# ── Basin visualization ───────────────────────────────────────────────────────

def visualize_basins(n_samples: int = 3, sigmas=(1, 3)):
    """Side-by-side basin visualization for NYU and POTHRGBD."""

    # NYU
    cfg = DATASETS["NYU"]
    pairs = load_nyu_pairs(cfg["csv_file"], cfg["root_dir"], max_items=n_samples)
    for rgb_path, depth_path in pairs:
        rgb = load_rgb(rgb_path)
        depth = load_depth(depth_path, cfg["depth_scale"])
        _plot_basins(rgb, depth, None, sigmas, title="NYU-Depth v2 (Global Concavity)")

    # POTHRGBD
    cfg = DATASETS["POTHRGBD"]
    index = index_pothrgbd(cfg["root_dir"])
    shown = 0
    for base_id, sample in index.items():
        if not all(k in sample for k in ("image", "depth", "label")):
            continue
        rgb = load_rgb(sample["image"])
        depth = load_depth(sample["depth"], cfg["depth_scale"])
        mask = load_mask_from_yolo(sample["label"], rgb.shape)
        if mask.sum() == 0:
            continue
        _plot_basins(rgb, depth, mask, sigmas, title=f"POTHRGBD – {base_id}")
        shown += 1
        if shown >= n_samples:
            break


def _plot_basins(rgb, depth, mask, sigmas, title):
    n_cols = 2 + len(sigmas)
    fig, axs = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))

    axs[0].imshow(rgb)
    axs[0].set_title("RGB")
    axs[0].axis("off")

    axs[1].imshow(normalize_depth_percentile(depth), cmap="magma")
    axs[1].set_title("Depth")
    axs[1].axis("off")

    for i, sigma in enumerate(sigmas):
        basin = compute_concavity(depth, sigma)
        if mask is not None:
            basin = basin * resize_mask_to_depth(mask, depth.shape)
        axs[2 + i].imshow(basin, cmap="jet")
        axs[2 + i].set_title(f"Basin σ={sigma}")
        axs[2 + i].axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


# ── Deepest-point stability ───────────────────────────────────────────────────

def analyze_stability(max_samples: int = 200, sigmas=(0, 1, 2)):
    """Analyse how much the deepest-point location shifts as sigma increases."""
    cfg = DATASETS["POTHRGBD"]
    index = index_pothrgbd(cfg["root_dir"])

    shifts, depth_deltas = [], []
    processed = 0

    for _, sample in index.items():
        if not all(k in sample for k in ("image", "depth", "label")):
            continue

        rgb = load_rgb(sample["image"])
        depth = load_depth(sample["depth"], cfg["depth_scale"])
        mask_rgb = load_mask_from_yolo(sample["label"], rgb.shape)
        mask = resize_mask_to_depth(mask_rgb, depth.shape)

        if mask.sum() < 50:
            continue

        from scipy import ndimage as ndi
        points, depths_at = [], []
        for s in sigmas:
            d_s = ndi.gaussian_filter(depth, sigma=s)
            pt = deepest_point(d_s, mask)
            if pt is None:
                break
            points.append(pt)
            depths_at.append(d_s[pt])

        if len(points) != len(sigmas):
            continue

        for i in range(len(points) - 1):
            dy = points[i + 1][0] - points[i][0]
            dx = points[i + 1][1] - points[i][1]
            shifts.append(np.sqrt(dx**2 + dy**2))
            depth_deltas.append(abs(depths_at[i + 1] - depths_at[i]))

        processed += 1
        if processed >= max_samples:
            break

    shifts = np.array(shifts)
    print("\n[Deepest-Point Stability – POTHRGBD]")
    print(f"  Samples processed         : {processed}")
    print(f"  Mean pixel shift          : {shifts.mean():.2f} px")
    print(f"  Median pixel shift        : {np.median(shifts):.2f} px")
    print(f"  95th-percentile shift     : {np.percentile(shifts, 95):.2f} px")


# ── Figure D1 ─────────────────────────────────────────────────────────────────

def visualize_overview(num_samples: int = 10):
    """Random sample grid: POTHRGBD | NYU-Depth v2 | Custom RGB-D."""
    import pandas as pd

    poth_depth_dir = DATASETS["POTHRGBD"]["depth_dir"]
    poth_img_dir = DATASETS["POTHRGBD"]["rgb_dir"]

    nyu_root = DATASETS["NYU"]["root_dir"]
    nyu_csv = pd.read_csv(os.path.join(nyu_root, "data/nyu2_test.csv"), header=None)
    nyu_samples = nyu_csv.sample(num_samples).values.tolist()

    custom_rgb_dir = DATASETS["CUSTOM"]["rgb_dir"]
    custom_depth_dir = DATASETS["CUSTOM"]["depth_dir"]

    poth_files = random.sample(os.listdir(poth_depth_dir), num_samples)
    custom_files = random.sample(os.listdir(custom_rgb_dir), num_samples)

    fig, axs = plt.subplots(num_samples * 2, 3, figsize=(10, 3 * num_samples))

    for i in range(num_samples):
        # POTHRGBD
        dn = poth_files[i]
        base_id = dn.replace("_depth.npy", "")
        img_f = [f for f in os.listdir(poth_img_dir) if base_id in f][0]
        rgb = cv2.cvtColor(cv2.imread(os.path.join(poth_img_dir, img_f)), cv2.COLOR_BGR2RGB)
        depth = np.load(os.path.join(poth_depth_dir, dn))
        axs[2 * i, 0].imshow(rgb)
        axs[2 * i + 1, 0].imshow(depth, cmap="inferno")

        # NYU
        rgb_p, d_p = nyu_samples[i]
        rgb = cv2.cvtColor(cv2.imread(os.path.join(nyu_root, rgb_p)), cv2.COLOR_BGR2RGB)
        d = cv2.imread(os.path.join(nyu_root, d_p), cv2.IMREAD_UNCHANGED)
        axs[2 * i, 1].imshow(rgb)
        axs[2 * i + 1, 1].imshow(d, cmap="inferno")

        # Custom
        rgb = cv2.cvtColor(cv2.imread(os.path.join(custom_rgb_dir, custom_files[i])), cv2.COLOR_BGR2RGB)
        dn_c = os.path.splitext(custom_files[i])[0].replace("color", "depth_meters") + ".npy"
        depth_c = np.load(os.path.join(custom_depth_dir, dn_c))
        axs[2 * i, 2].imshow(rgb)
        axs[2 * i + 1, 2].imshow(depth_c, cmap="inferno")

        for j in range(3):
            axs[2 * i, j].axis("off")
            axs[2 * i + 1, j].axis("off")

    axs[0, 0].set_title("POTHRGBD")
    axs[0, 1].set_title("NYU-Depth v2")
    axs[0, 2].set_title("Custom RGB-D")

    plt.tight_layout()
    plt.savefig("fig_D1_dataset_overview.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=["audit", "basins", "stability", "overview"],
        default="audit",
    )
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    if args.task == "audit":
        audit_depth()
    elif args.task == "basins":
        visualize_basins(n_samples=args.n)
    elif args.task == "stability":
        analyze_stability(max_samples=200)
    elif args.task == "overview":
        visualize_overview(num_samples=args.n)

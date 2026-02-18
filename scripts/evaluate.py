"""
Inference, ablation evaluation, and figure generation.

Usage:
    python -m scripts.evaluate --ckpt basin_model.pth --task vis
    python -m scripts.evaluate --ckpt basin_model.pth --task ablation
    python -m scripts.evaluate --ckpt basin_model.pth --task save
"""

import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch

from config.config import DATASETS, INFERENCE_SAVE_DIR, INFERENCE_INDICES
from src.datasets import POTHRGBDBasinDataset
from src.geometry import extract_boundary, sample_pixels
from src.models import BasinNet


def load_model(ckpt_path: str, device) -> BasinNet:
    model = BasinNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


# ── Visualization ─────────────────────────────────────────────────────────────

def visualize_predictions(dataset, model, device, n_samples: int = 3):
    indices = random.sample(range(len(dataset)), n_samples)
    for idx in indices:
        rgb, basin_gt, mask = dataset[idx]
        with torch.no_grad():
            pred = torch.sigmoid(model(rgb.unsqueeze(0).to(device))).cpu().squeeze().numpy()

        rgb_np = rgb.permute(1, 2, 0).numpy()
        basin_np = basin_gt.squeeze().numpy()
        mask_np = mask.squeeze().numpy()
        pred_masked = pred * mask_np

        fig, axs = plt.subplots(1, 4, figsize=(16, 4))
        axs[0].imshow(rgb_np); axs[0].set_title("RGB")
        axs[1].imshow(basin_np, cmap="hot"); axs[1].set_title("GT Basin")
        axs[2].imshow(pred_masked, cmap="hot"); axs[2].set_title("Predicted Basin")
        overlay = rgb_np.copy()
        overlay[..., 0] = np.clip(overlay[..., 0] + pred_masked * 0.8, 0, 1)
        axs[3].imshow(overlay); axs[3].set_title("Overlay")
        for ax in axs: ax.axis("off")
        plt.tight_layout(); plt.show()


# ── Save inference figures ────────────────────────────────────────────────────

def save_inference(dataset, model, device, indices=None):
    indices = indices or INFERENCE_INDICES
    os.makedirs(INFERENCE_SAVE_DIR, exist_ok=True)

    for idx in indices:
        if idx >= len(dataset):
            continue
        rgb, _, mask = dataset[idx]
        with torch.no_grad():
            pred = torch.sigmoid(model(rgb.unsqueeze(0).to(device))).cpu().squeeze().numpy()

        rgb_np = rgb.permute(1, 2, 0).numpy()
        mask_np = mask.squeeze().numpy()
        pred_masked = pred * mask_np

        plt.imsave(f"{INFERENCE_SAVE_DIR}/sample_{idx}_rgb.png", rgb_np)
        plt.imsave(f"{INFERENCE_SAVE_DIR}/sample_{idx}_basin.png", pred_masked, cmap="hot")
        overlay = rgb_np.copy()
        overlay[..., 0] = np.clip(overlay[..., 0] + pred_masked * 0.8, 0, 1)
        plt.imsave(f"{INFERENCE_SAVE_DIR}/sample_{idx}_overlay.png", overlay)
        print(f"Saved sample {idx}")


# ── Pairwise ranking accuracy ─────────────────────────────────────────────────

def pairwise_ranking_accuracy(dataset, model, device, n_samples=100, pairs_per_image=50):
    correct, total = 0, 0
    for i in range(min(n_samples, len(dataset))):
        rgb, basin_gt, mask = dataset[i]
        with torch.no_grad():
            pred = model(rgb.unsqueeze(0).to(device)).squeeze(0).squeeze(0).cpu().numpy()

        basin_np = basin_gt.squeeze().numpy()
        mask_np = mask.squeeze().numpy()
        boundary_np = extract_boundary(mask_np, width=3)

        interior_idx = sample_pixels(basin_np > 0.5, num_samples=pairs_per_image)
        boundary_idx = sample_pixels(boundary_np > 0, num_samples=pairs_per_image)

        if interior_idx is None or boundary_idx is None:
            continue

        iy, ix = interior_idx
        by, bx = boundary_idx
        n = min(len(iy), len(by))
        correct += np.sum(pred[iy[:n], ix[:n]] < pred[by[:n], bx[:n]])
        total += n

    acc = correct / max(total, 1)
    print(f"Pairwise Ranking Accuracy: {acc*100:.2f}%  (pairs evaluated: {total})")
    return acc


# ── Score separation histogram ────────────────────────────────────────────────

def score_separation(dataset, model, device, n_samples=50):
    interior_scores, boundary_scores = [], []
    for i in range(min(n_samples, len(dataset))):
        rgb, basin_gt, mask = dataset[i]
        with torch.no_grad():
            pred = torch.sigmoid(model(rgb.unsqueeze(0).to(device))).cpu().squeeze().numpy()

        basin_np = basin_gt.squeeze().numpy()
        mask_np = mask.squeeze().numpy()
        boundary_np = extract_boundary(mask_np, width=5)

        interior_scores.extend(pred[basin_np > 0.5].tolist())
        boundary_scores.extend(pred[boundary_np > 0].tolist())

    plt.figure(figsize=(6, 4))
    plt.hist(interior_scores, bins=40, alpha=0.7, label="Basin Interior")
    plt.hist(boundary_scores, bins=40, alpha=0.7, label="Boundary")
    plt.legend()
    plt.xlabel("Predicted Basin Score")
    plt.title("Interior vs Boundary Score Distribution")
    plt.tight_layout(); plt.show()

    print(f"Mean interior score : {np.mean(interior_scores):.3f}")
    print(f"Mean boundary score : {np.mean(boundary_scores):.3f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--task", choices=["vis", "save", "ablation", "separation"], default="vis")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)

    dataset = POTHRGBDBasinDataset(
        root_dir=DATASETS["POTHRGBD"]["root_dir"],
        depth_scale=DATASETS["POTHRGBD"]["depth_scale"],
        max_samples=600,
    )

    if args.task == "vis":
        visualize_predictions(dataset, model, device, n_samples=args.n)
    elif args.task == "save":
        save_inference(dataset, model, device)
    elif args.task == "ablation":
        pairwise_ranking_accuracy(dataset, model, device)
    elif args.task == "separation":
        score_separation(dataset, model, device)

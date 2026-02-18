"""
Loss functions for concavity and basin training.
"""

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import extract_boundary, sample_pixels


def concavity_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy loss for concavity prediction."""
    return F.binary_cross_entropy_with_logits(pred, target)


def basin_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mask-restricted BCE loss.

    Only pixels where *mask* > 0 contribute to the loss.  Returns a zero
    gradient-safe tensor when the mask is empty.
    """
    pred = pred * mask
    target = target * mask

    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)

    return F.binary_cross_entropy_with_logits(pred, target)


def ranking_loss(
    pred_logits: torch.Tensor,
    basin_gt: torch.Tensor,
    mask: torch.Tensor,
    margin: float = 0.1,
) -> torch.Tensor:
    """Batch-safe pairwise ranking loss.

    Encourages basin interior scores to be *lower* than boundary scores
    (i.e. deeper = lower predicted score).

    Args:
        pred_logits: [B, 1, H, W]
        basin_gt: [B, 1, H, W]
        mask: [B, 1, H, W]
        margin: Hinge margin.
    """
    B = pred_logits.shape[0]
    total_loss = 0.0
    valid_samples = 0

    for i in range(B):
        pred = pred_logits[i, 0]
        basin = basin_gt[i, 0]
        m = mask[i, 0]

        basin_pixels = (basin > 0.5).cpu().numpy()
        m_np = m.detach().cpu().numpy().astype(np.uint8)

        boundary_np = extract_boundary(m_np, width=5)

        basin_idx = sample_pixels(basin_pixels)
        boundary_idx = sample_pixels(boundary_np)

        if basin_idx is None or boundary_idx is None:
            continue

        by, bx = basin_idx
        oy, ox = boundary_idx
        n = min(len(by), len(oy))
        if n == 0:
            continue

        Rin = pred[by[:n], bx[:n]]
        Rout = pred[oy[:n], ox[:n]]
        total_loss += torch.relu(Rin - Rout + margin).mean()
        valid_samples += 1

    if valid_samples == 0:
        return torch.tensor(0.0, device=pred_logits.device)

    return total_loss / valid_samples


def combined_loss(
    pred: torch.Tensor,
    basin_gt: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> torch.Tensor:
    """Weighted sum of basin BCE and ranking losses (A1 / A3 variants)."""
    return alpha * basin_loss(pred, basin_gt, mask) + beta * ranking_loss(pred, basin_gt, mask)

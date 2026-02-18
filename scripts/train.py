"""
Training routines for Stage-1 (ConcavityNet) and Stage-2 (BasinNet).

Usage:
    python -m scripts.train --stage 1          # train ConcavityNet on NYU
    python -m scripts.train --stage 2          # train BasinNet on POTHRGBD
    python -m scripts.train --stage 2 --rank   # A1/A3: add ranking loss
"""

import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.config import DATASETS, LEARNING_RATE, BATCH_SIZE, NUM_WORKERS
from src.datasets import NYUConcavityDataset, POTHRGBDBasinDataset
from src.losses import concavity_loss, basin_loss, combined_loss
from src.models import ConcavityNet, BasinNet


# ── Stage 1: ConcavityNet ─────────────────────────────────────────────────────

def train_concavity(epochs: int = 25) -> ConcavityNet:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = NYUConcavityDataset(
        csv_file=DATASETS["NYU"]["csv_file"],
        root_dir=DATASETS["NYU"]["root_dir"],
        depth_scale=DATASETS["NYU"]["depth_scale"],
        max_samples=800,
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

    model = ConcavityNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for rgb, conc_gt in tqdm(loader, desc=f"[Stage-1] Epoch {epoch+1}/{epochs}"):
            rgb, conc_gt = rgb.to(device), conc_gt.to(device)
            pred = model(rgb)
            loss = concavity_loss(pred, conc_gt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"  Loss: {epoch_loss / len(loader):.4f}")

    torch.save(model.state_dict(), "concavity_model.pth")
    print("✅ Saved concavity_model.pth")
    return model


# ── Stage 2: BasinNet ─────────────────────────────────────────────────────────

def train_basin(
    concavity_model: ConcavityNet | None = None,
    epochs: int = 14,
    use_ranking: bool = False,
    alpha: float = 1.0,
    beta: float = 0.5,
) -> BasinNet:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = POTHRGBDBasinDataset(
        root_dir=DATASETS["POTHRGBD"]["root_dir"],
        depth_scale=DATASETS["POTHRGBD"]["depth_scale"],
        max_samples=600,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0, pin_memory=True)

    if concavity_model is not None:
        concavity_model.to(device)
    model = BasinNet(pretrained_concavity=concavity_model).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE
    )

    loss_fn = combined_loss if use_ranking else basin_loss

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        desc = f"[Stage-2{'(rank)' if use_ranking else ''}] Epoch {epoch+1}/{epochs}"
        for rgb, basin_gt, mask in tqdm(loader, desc=desc):
            rgb, basin_gt, mask = rgb.to(device), basin_gt.to(device), mask.to(device)
            pred = model(rgb)
            loss = (
                combined_loss(pred, basin_gt, mask, alpha=alpha, beta=beta)
                if use_ranking
                else basin_loss(pred, basin_gt, mask)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"  Loss: {epoch_loss / len(loader):.4f}")

    torch.save(model.state_dict(), "basin_model.pth")
    print("✅ Saved basin_model.pth")
    return model


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--rank", action="store_true", help="Use ranking loss (Stage-2 only)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--concavity_ckpt", default=None, help="Path to concavity_model.pth")
    args = parser.parse_args()

    if args.stage == 1:
        train_concavity(epochs=args.epochs or 25)
    else:
        concavity_model = None
        if args.concavity_ckpt:
            concavity_model = ConcavityNet()
            concavity_model.load_state_dict(torch.load(args.concavity_ckpt, map_location="cpu"))
        train_basin(
            concavity_model=concavity_model,
            epochs=args.epochs or 14,
            use_ranking=args.rank,
        )

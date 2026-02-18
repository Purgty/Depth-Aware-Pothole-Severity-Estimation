# Pothole Detection via RGB-D Concavity and Basin Analysis

A research pipeline for pothole detection and depth estimation using RGB-D data. The system combines a two-stage neural network approach — concavity supervision from NYU-Depth v2 followed by basin detection on POTHRGBD — with optional pairwise ranking loss to improve geometric separation.

## Architecture Overview

```
Stage 1 — ConcavityNet (NYU-Depth v2)
    ResNet-18 encoder → concavity head
    Supervised by Laplacian-of-Gaussian depth features

Stage 2 — BasinNet (POTHRGBD)
    Frozen Stage-1 encoder + new basin head
    Supervised by percentile-depth basin ground truth
    Optional pairwise ranking loss (interior vs boundary)
```

### Ablation Variants

| ID | Description |
|----|-------------|
| **A0** | Basin only (no concavity, no ranking) |
| **A1** | Basin + Ranking loss |
| **A2** | Concavity encoder + Basin (no ranking) |
| **A3** | Full model: Concavity + Basin + Ranking |

## Datasets

| Dataset | Description | Source |
|---------|-------------|--------|
| **POTHRGBD** | RGB + depth (.npy) + YOLO polygon labels | Kaggle |
| **NYU-Depth v2** | Indoor RGB-D pairs (CSV index) | Kaggle |
| **Custom RGB-D** | Intel RealSense captures | Kaggle |

## Project Structure

```
pothole-audit/
├── config/
│   └── config.py          # Dataset paths and hyperparameters
├── src/
│   ├── data_utils.py      # Loaders for RGB, depth, YOLO masks, NYU CSV
│   ├── depth_utils.py     # Depth normalization and visualization helpers
│   ├── geometry.py        # Concavity, basin, deepest-point, boundary utilities
│   ├── datasets.py        # PyTorch Dataset classes
│   ├── models.py          # ConcavityNet and BasinNet (all ablation variants)
│   └── losses.py          # Concavity, basin BCE, ranking, combined losses
├── scripts/
│   ├── train.py           # Stage-1 and Stage-2 training
│   ├── evaluate.py        # Inference, ablation metrics, figure saving
│   └── audit.py           # Dataset audit and visualization
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt

# ZoeDepth (optional – only required for fusion experiments)
git clone https://github.com/isl-org/ZoeDepth.git
cd ZoeDepth && pip install -e .
```

## Usage

### 1. Configure Paths

Edit `config/config.py` to point to your dataset directories before running any scripts.

### 2. Audit Datasets

```bash
python -m scripts.audit --task audit          # depth quality stats
python -m scripts.audit --task basins --n 5   # basin visualization
python -m scripts.audit --task stability      # deepest-point stability
python -m scripts.audit --task overview       # Figure D1 sample grid
```

### 3. Train

```bash
# Stage 1 – ConcavityNet on NYU-Depth v2 (A2/A3 baseline)
python -m scripts.train --stage 1 --epochs 25

# Stage 2 – BasinNet on POTHRGBD
# A0: no concavity, no ranking
python -m scripts.train --stage 2 --epochs 14

# A1: no concavity, with ranking
python -m scripts.train --stage 2 --rank --epochs 14

# A2/A3: with concavity encoder
python -m scripts.train --stage 2 --concavity_ckpt concavity_model.pth --epochs 14
python -m scripts.train --stage 2 --concavity_ckpt concavity_model.pth --rank --epochs 14
```

### 4. Evaluate

```bash
python -m scripts.evaluate --ckpt basin_model.pth --task vis         # visualize predictions
python -m scripts.evaluate --ckpt basin_model.pth --task ablation    # pairwise ranking accuracy
python -m scripts.evaluate --ckpt basin_model.pth --task separation  # score separation histogram
python -m scripts.evaluate --ckpt basin_model.pth --task save        # save inference figures
```

## Key Methods

### Concavity Ground Truth
Basin regions are identified using the Laplacian of the Gaussian-smoothed depth map. The top 10 % of negative Laplacian responses within the valid depth region are labelled as concave.

### Basin Ground Truth
For POTHRGBD, the deepest 10 % of valid pixels within the YOLO segmentation mask are labelled as basin.

### Pairwise Ranking Loss
Encourages the model to assign lower scores to basin-interior pixels relative to mask-boundary pixels via a hinge loss with configurable margin.

## Evaluation Metric

**Pairwise Ranking Accuracy** — fraction of (interior, boundary) pixel pairs where the predicted basin score is correctly ordered (interior < boundary).

## Citation

If you use this code in research, please cite the original POTHRGBD and NYU-Depth v2 datasets appropriately.

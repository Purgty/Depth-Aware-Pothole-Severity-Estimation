"""
Configuration for Pothole Detection Pipeline.
Update dataset paths before running.
"""

DATASETS = {
    "POTHRGBD": {
        "root_dir": "/kaggle/input/pothrgbd-rgb-and-depth-images-of-potholes/PUBLIC POTHOLE DATASET",
        "rgb_dir": "/kaggle/input/pothrgbd-rgb-and-depth-images-of-potholes/PUBLIC POTHOLE DATASET/images",
        "depth_dir": "/kaggle/input/pothrgbd-rgb-and-depth-images-of-potholes/PUBLIC POTHOLE DATASET/depths",
        "mask_dir": "/kaggle/input/pothrgbd-rgb-and-depth-images-of-potholes/PUBLIC POTHOLE DATASET/labels",
        "depth_scale": 1.0,
    },
    "NYU": {
        "csv_file": "/kaggle/input/nyu-depth-v2/nyu_data/data/nyu2_train.csv",
        "root_dir": "/kaggle/input/nyu-depth-v2/nyu_data",
        "depth_scale": 0.001,  # mm → meters
    },
    "CUSTOM": {
        "root_dir": "/kaggle/input/custom-depth-dataset-intel/custom_dataset",
        "rgb_dir": "/kaggle/input/custom-depth-dataset-intel/custom_dataset/rgb",
        "depth_dir": "/kaggle/input/custom-depth-dataset-intel/custom_dataset/depth",
    },
}

# Training dimensions
TRAIN_H, TRAIN_W = 320, 320

# Concavity smoothing sigmas to evaluate
SMOOTHING_SIGMAS = [0, 1, 2, 3]

# Default training hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 4
NUM_WORKERS = 2

# Ablation study IDs
ABLATIONS = {
    "A0": "Basin only (no concavity, no ranking)",
    "A1": "Basin + Ranking (no concavity)",
    "A2": "Concavity + Basin (no ranking)",
    "A3": "Full: Concavity + Basin + Ranking",
}

# Inference output directory
INFERENCE_SAVE_DIR = "inference_results"
INFERENCE_INDICES = [0, 5, 12, 25, 40, 11, 18, 24, 28, 59, 71, 82, 48, 91]

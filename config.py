"""
config.py
---------
Central configuration for the multilabel classification project.
All paths, hyperparameters, and constants live here.
Change values in this file to tune the experiment.
"""

import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR     = os.path.join(BASE_DIR, "images")
LABELS_FILE    = os.path.join(BASE_DIR, "labels.txt")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "model_weights.pth")
LOSS_CURVE_PATH = os.path.join(BASE_DIR, "loss_curve.png")

# ─────────────────────────────────────────────
# Dataset / Label Settings
# ─────────────────────────────────────────────
NUM_CLASSES  = 4
ATTR_NAMES   = ["Attr1", "Attr2", "Attr3", "Attr4"]
NA_SENTINEL  = -1.0   # float value used to mark NA entries in label tensors
THRESHOLD    = 0.5    # sigmoid threshold for positive prediction at inference

# ─────────────────────────────────────────────
# Image Settings
# ─────────────────────────────────────────────
IMAGE_SIZE   = 224    # model input spatial resolution
RESIZE_SIZE  = 256    # resize before center-crop (validation pipeline)

# ─────────────────────────────────────────────
# Training Hyperparameters
# ─────────────────────────────────────────────
BATCH_SIZE   = 32
NUM_EPOCHS   = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-4

# LR Scheduler (StepLR): decay LR by GAMMA every STEP_SIZE epochs
LR_STEP_SIZE = 7
LR_GAMMA     = 0.1

# Fraction of data used for training (rest goes to validation)
TRAIN_SPLIT  = 0.8

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
RANDOM_SEED  = 42

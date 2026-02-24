"""
dataset.py
----------
Custom PyTorch Dataset for multilabel image classification.

Key design decisions
--------------------
1. NA Handling
   Labels are stored as float tensors where:
     1.0  → attribute present
     0.0  → attribute absent
     -1.0 → NA (information not available, config.NA_SENTINEL)
   A boolean mask is computed on-the-fly in the loss function so that
   NA entries do NOT contribute to the gradient. The image is still used
   for training on the non-NA attributes.

2. Class Imbalance
   - Per-attribute positive weights are computed from the label distribution
     and returned by `compute_pos_weights()`. These are fed to
     BCEWithLogitsLoss(pos_weight=...) so the minority (positive) class
     is penalised more.
   - A per-image sample weight is exposed via `get_sample_weights()` for
     use with WeightedRandomSampler, giving rarer positive-label images
     a higher chance of being selected each epoch.
"""

import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

import config


# ─────────────────────────────────────────────────────────────────────────────
# Label Parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_labels(labels_file: str):
    """
    Parse the labels.txt file into a list of (image_name, label_tensor) tuples.

    File format (tab/space separated):
        Image Name   Attr1   Attr2   Attr3   Attr4
        image_0.jpg  1       NA      0       1
        ...

    Returns
    -------
    list of (str, torch.FloatTensor)
        Each tensor has shape (NUM_CLASSES,) with values in {0.0, 1.0, NA_SENTINEL}.
    """
    records = []

    with open(labels_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Find the header line (contains "Image Name" or similar)
    header_idx = 0
    for i, line in enumerate(lines):
        if "image name" in line.lower() or "attr" in line.lower():
            header_idx = i
            break

    data_lines = lines[header_idx + 1:]

    for line in data_lines:
        parts = line.split()
        if len(parts) < config.NUM_CLASSES + 1:
            continue  # skip malformed lines

        image_name = parts[0]
        raw_labels = parts[1: config.NUM_CLASSES + 1]

        label_values = []
        for raw in raw_labels:
            if raw.strip().upper() == "NA":
                label_values.append(config.NA_SENTINEL)
            else:
                try:
                    label_values.append(float(raw))
                except ValueError:
                    # Unexpected token — treat as NA
                    label_values.append(config.NA_SENTINEL)

        label_tensor = torch.tensor(label_values, dtype=torch.float32)
        records.append((image_name, label_tensor))

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────

# ImageNet normalisation statistics
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transforms() -> transforms.Compose:
    """Data augmentation pipeline for training images."""
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_val_transforms() -> transforms.Compose:
    """Deterministic preprocessing pipeline for validation/inference."""
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Class
# ─────────────────────────────────────────────────────────────────────────────

class MultiLabelDataset(Dataset):
    """
    PyTorch Dataset for multilabel image classification with NA support.

    Parameters
    ----------
    records : list of (str, torch.FloatTensor)
        Output of parse_labels().
    images_dir : str
        Path to the directory containing image files.
    transform : callable, optional
        torchvision transform to apply to each image.
    """

    def __init__(self, records, images_dir: str, transform=None):
        self.records    = records
        self.images_dir = images_dir
        self.transform  = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        image_name, label = self.records[idx]
        image_path = os.path.join(self.images_dir, image_name)

        # Load image — convert to RGB to handle grayscale or RGBA images
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

    # ── Helpers for imbalance handling ──────────────────────────────────────

    def compute_pos_weights(self) -> torch.Tensor:
        """
        Compute per-attribute positive class weights for BCEWithLogitsLoss.

        pos_weight[i] = (#negatives for attr i) / (#positives for attr i)

        Only non-NA labels are counted. A floor of 1 is used to avoid
        division by zero if an attribute has no positive examples.

        Returns
        -------
        torch.FloatTensor of shape (NUM_CLASSES,)
        """
        pos_counts = torch.zeros(config.NUM_CLASSES)
        neg_counts = torch.zeros(config.NUM_CLASSES)

        for _, label in self.records:
            for i in range(config.NUM_CLASSES):
                if label[i] == config.NA_SENTINEL:
                    continue
                elif label[i] == 1.0:
                    pos_counts[i] += 1
                else:
                    neg_counts[i] += 1

        # Avoid division by zero
        pos_counts = torch.clamp(pos_counts, min=1.0)
        pos_weights = neg_counts / pos_counts
        return pos_weights

    def get_sample_weights(self) -> list:
        """
        Compute a per-image sampling weight for WeightedRandomSampler.

        Images that contain at least one positive (=1) label receive a
        weight proportional to the rarity of their rarest positive attribute.
        Images with all zeros (or all NA) receive a baseline weight of 1.0.

        Returns
        -------
        list of float, length == len(self.records)
        """
        # First pass: count positives per attribute
        pos_counts = [0] * config.NUM_CLASSES
        total = len(self.records)
        for _, label in self.records:
            for i in range(config.NUM_CLASSES):
                if label[i] == 1.0:
                    pos_counts[i] += 1

        # Inverse frequency weight per attribute
        attr_weights = []
        for cnt in pos_counts:
            attr_weights.append(total / max(cnt, 1))

        # Second pass: assign weight to each image
        sample_weights = []
        for _, label in self.records:
            weight = 1.0  # baseline
            for i in range(config.NUM_CLASSES):
                if label[i] == 1.0:
                    weight = max(weight, attr_weights[i])
            sample_weights.append(weight)

        return sample_weights

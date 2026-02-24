"""
train.py
--------
Training script for the multilabel image classification model.

What this script does
---------------------
1.  Parses the labels file and creates train / validation splits.
2.  Builds DataLoaders:
      - WeightedRandomSampler for training (handles class imbalance).
      - Standard sampler for validation.
3.  Loads a ResNet-50 model pre-trained on ImageNet (fine-tuning).
4.  Defines a masked BCEWithLogitsLoss with per-attribute pos_weight
    so that:
      a) NA entries do not contribute to the loss.
      b) the minority (positive) class is penalised more heavily.
5.  Runs the training loop, recording loss at every iteration.
6.  Saves the best model (lowest validation loss) to MODEL_SAVE_PATH.
7.  Plots and saves the per-iteration training loss curve.

Usage
-----
    python train.py
"""

import os
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
import matplotlib
matplotlib.use("Agg")           # non-interactive backend — safe for servers
import matplotlib.pyplot as plt

import config
from dataset import (
    MultiLabelDataset,
    parse_labels,
    get_train_transforms,
    get_val_transforms,
)
from model import get_model


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Masked Loss
# ─────────────────────────────────────────────────────────────────────────────

def masked_bce_loss(
    criterion: nn.BCEWithLogitsLoss,
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute BCEWithLogitsLoss while ignoring NA entries.

    Parameters
    ----------
    criterion : nn.BCEWithLogitsLoss
        Loss function with reduction='none' and pos_weight pre-set.
    logits : Tensor (B, NUM_CLASSES)
        Raw model outputs (before sigmoid).
    labels : Tensor (B, NUM_CLASSES)
        Float labels in {0.0, 1.0, NA_SENTINEL}.

    Returns
    -------
    Scalar tensor — mean loss over all non-NA (image, attribute) pairs.
    """
    # Boolean mask: True where the label is NOT NA
    mask = (labels != config.NA_SENTINEL)           # (B, NUM_CLASSES)

    # Replace NA values with 0.0 temporarily so BCEWithLogitsLoss won't NaN
    safe_labels = labels.clone()
    safe_labels[~mask] = 0.0

    # Element-wise loss (reduction='none')
    loss_matrix = criterion(logits, safe_labels)    # (B, NUM_CLASSES)

    # Zero out NA positions, then average over valid positions
    loss_matrix = loss_matrix * mask.float()
    num_valid   = mask.float().sum().clamp(min=1.0)
    return loss_matrix.sum() / num_valid


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(records):
    """
    Split records into train/val, create Datasets, and return DataLoaders.

    Parameters
    ----------
    records : list of (str, Tensor)
        Output of parse_labels().

    Returns
    -------
    train_loader, val_loader : DataLoader, DataLoader
    train_dataset : MultiLabelDataset  (needed for pos_weights computation)
    """
    n_total = len(records)
    n_train = int(n_total * config.TRAIN_SPLIT)
    n_val   = n_total - n_train

    # Reproducible random split
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    train_records, val_records = random_split(records, [n_train, n_val], generator=generator)

    train_dataset = MultiLabelDataset(
        list(train_records), config.IMAGES_DIR, transform=get_train_transforms()
    )
    val_dataset = MultiLabelDataset(
        list(val_records), config.IMAGES_DIR, transform=get_val_transforms()
    )

    # --- WeightedRandomSampler for training ---
    sample_weights = train_dataset.get_sample_weights()
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    _pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        num_workers=2,
        pin_memory=_pin,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=_pin,
    )

    return train_loader, val_loader, train_dataset


# ─────────────────────────────────────────────────────────────────────────────
# Loss Curve Plot
# ─────────────────────────────────────────────────────────────────────────────

def save_loss_curve(iteration_losses: list, save_path: str):
    """
    Plot and save the per-iteration training loss curve.

    Parameters
    ----------
    iteration_losses : list of float
        Loss value recorded at every training iteration.
    save_path : str
        File path for the saved PNG.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(iteration_losses) + 1), iteration_losses, linewidth=0.8)
    plt.xlabel("iteration_number")
    plt.ylabel("training_loss")
    plt.title("Aimonk_multilabel_problem")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[train] Loss curve saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate(model, val_loader, criterion, device):
    """Run one validation pass and return mean loss."""
    model.eval()
    total_loss = 0.0
    steps = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss   = masked_bce_loss(criterion, logits, labels)
            total_loss += loss.item()
            steps += 1

    return total_loss / max(steps, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train():
    set_seed(config.RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}")

    # ── 1. Data ────────────────────────────────────────────────────────────
    print(f"[train] Parsing labels from: {config.LABELS_FILE}")
    records = parse_labels(config.LABELS_FILE)
    print(f"[train] Total samples: {len(records)}")

    train_loader, val_loader, train_dataset = build_dataloaders(records)
    print(
        f"[train] Train batches: {len(train_loader)} | "
        f"Val batches: {len(val_loader)}"
    )

    # ── 2. Model ───────────────────────────────────────────────────────────
    model = get_model(pretrained=True).to(device)
    print("[train] Loaded ResNet-50 with ImageNet weights.")

    # ── 3. Loss ────────────────────────────────────────────────────────────
    pos_weights = train_dataset.compute_pos_weights().to(device)
    print(f"[train] pos_weights: {pos_weights.tolist()}")

    # reduction='none' so we can apply the NA mask manually
    criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weights)

    # ── 4. Optimizer & Scheduler ───────────────────────────────────────────
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA
    )

    # ── 5. Training Loop ───────────────────────────────────────────────────
    best_val_loss  = float("inf")
    iteration_losses = []   # one entry per training iteration (batch)

    print(f"\n[train] Starting training for {config.NUM_EPOCHS} epochs...\n")

    for epoch in range(1, config.NUM_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss   = masked_bce_loss(criterion, logits, labels)
            loss.backward()
            optimizer.step()

            batch_loss = loss.item()
            iteration_losses.append(batch_loss)
            epoch_loss += batch_loss

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"  Epoch [{epoch:>3}/{config.NUM_EPOCHS}] "
                    f"Iter [{batch_idx + 1:>4}/{len(train_loader)}] "
                    f"Loss: {batch_loss:.4f}"
                )

        avg_train_loss = epoch_loss / max(len(train_loader), 1)
        val_loss       = validate(model, val_loader, criterion, device)
        elapsed        = time.time() - t0

        print(
            f"\nEpoch {epoch:>3}/{config.NUM_EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"Time: {elapsed:.1f}s\n"
        )

        # Save best model by validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f}) → {config.MODEL_SAVE_PATH}\n")

        scheduler.step()

    # ── 6. Loss Curve ──────────────────────────────────────────────────────
    save_loss_curve(iteration_losses, config.LOSS_CURVE_PATH)

    print("\n[train] Training complete.")
    print(f"  Best validation loss : {best_val_loss:.4f}")
    print(f"  Model weights saved  : {config.MODEL_SAVE_PATH}")
    print(f"  Loss curve saved     : {config.LOSS_CURVE_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train()

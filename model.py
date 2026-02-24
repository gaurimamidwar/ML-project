"""
model.py
--------
Model definition for multilabel classification.

Uses torchvision's ResNet-50 pretrained on ImageNet and replaces the
final fully-connected layer with a new linear head outputting NUM_CLASSES
logits (one per attribute).

No sigmoid is applied here — BCEWithLogitsLoss in the training loop
handles that more numerically stably.
"""

import torch
import torch.nn as nn
from torchvision import models

import config


def get_model(pretrained: bool = True) -> nn.Module:
    """
    Build and return a fine-tune-ready ResNet-50 for multilabel classification.

    Parameters
    ----------
    pretrained : bool
        If True, load ImageNet pretrained weights (default: True).

    Returns
    -------
    torch.nn.Module
        ResNet-50 with a custom classification head of size NUM_CLASSES.
    """
    # Load pretrained ResNet-50
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)

    # Replace the final FC layer
    # Original: Linear(2048, 1000) for ImageNet classes
    # New     : Linear(2048, NUM_CLASSES) for our attributes
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, config.NUM_CLASSES)

    # All backbone parameters are trainable (full fine-tuning).
    # If GPU/compute is limited, uncomment the block below to freeze
    # the first three layer groups and only train layer4 + fc:
    #
    # freeze_until = ["layer4", "fc"]
    # for name, param in model.named_parameters():
    #     if not any(name.startswith(u) for u in freeze_until):
    #         param.requires_grad = False

    return model


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """
    Load a trained model from a checkpoint file.

    Parameters
    ----------
    checkpoint_path : str
        Path to the saved .pth file produced by train.py.
    device : torch.device
        Device to map the checkpoint to.

    Returns
    -------
    torch.nn.Module in eval mode.
    """
    model = get_model(pretrained=False)  # architecture without pretrained weights
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

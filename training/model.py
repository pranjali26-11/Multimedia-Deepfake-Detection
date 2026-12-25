"""
model.py — Pretrained ResNet18 Transfer Learning Model Builder (Stage 4)

Replaces ResNet18's 1000-class ImageNet head with:
    Dropout(p) -> Linear(512, 2)

Output logits correspond to:
    index 0 -> real  (API: "genuine")
    index 1 -> fake  (API: "potentially_manipulated")
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from training.config import DEFAULT_DROPOUT, NUM_CLASSES


def build_resnet18_classifier(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = DEFAULT_DROPOUT,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    Construct a ResNet18 binary classifier for deepfake detection.

    Args:
        num_classes: Number of output classes (2: real/genuine vs fake/manipulated).
        pretrained: Load ImageNet-pretrained weights (recommended for transfer learning).
        dropout: Dropout probability before final linear classification layer.
        freeze_backbone: If True, freeze convolutional backbone parameters and train
            only the classifier head (useful for warm-up or tiny datasets).
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}

"""Backbone factory supporting CNNs (ResNet50, DenseNet121) and modern architectures (ConvNeXt, Swin)."""

from __future__ import annotations

import math
from typing import Callable, Optional

import timm
import torch
import torch.nn as nn

ARCH_TIMM_MAP = {
    "resnet50": "resnet50",
    "densenet121": "densenet121",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}


class BinaryClassifierWrapper(nn.Module):
    """Wraps a timm backbone with an explicit dropout layer before the single-logit head."""

    def __init__(self, backbone: nn.Module, in_features: int, dropout_rate: float = 0.2) -> None:
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        feats = self.dropout(feats)
        return self.classifier(feats).squeeze(-1)


def build_model(
    arch_name: str,
    pretrained: bool = True,
    dropout_rate: float = 0.2,
) -> nn.Module:
    """Create a binary Chest X-ray classifier for the requested architecture."""
    key = arch_name.lower()
    if key not in ARCH_TIMM_MAP:
        raise ValueError(f"Unsupported architecture '{arch_name}'. Choose from {list(ARCH_TIMM_MAP)}.")

    timm_name = ARCH_TIMM_MAP[key]
    backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
    in_features = backbone.num_features
    return BinaryClassifierWrapper(backbone=backbone, in_features=in_features, dropout_rate=dropout_rate)


def get_target_layer(model: nn.Module, arch_name: str) -> nn.Module:
    """Return the final spatial feature layer for CAM-based XAI methods."""
    key = arch_name.lower()
    bb = model.backbone if hasattr(model, "backbone") else model

    if key == "resnet50":
        return bb.layer4[-1]
    if key == "densenet121":
        return bb.features.denseblock4
    if key == "convnext_tiny":
        return bb.stages[-1].blocks[-1]
    if key == "swin_tiny":
        return bb.layers[-1].blocks[-1].norm1
    raise ValueError(f"No CAM target layer configured for '{arch_name}'.")


def get_reshape_transform(arch_name: str) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """Return tensor reshape transform required by pytorch-grad-cam for Swin Transformers."""
    if arch_name.lower() != "swin_tiny":
        return None

    def _swin_reshape(tensor: torch.Tensor) -> torch.Tensor:
        # Handle both (B, H, W, C) and flattened (B, N, C) token tensors
        if tensor.ndim == 4:
            return tensor.permute(0, 3, 1, 2).contiguous()
        if tensor.ndim == 3:
            b, n, c = tensor.shape
            side = int(math.sqrt(n))
            return tensor.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
        return tensor

    return _swin_reshape

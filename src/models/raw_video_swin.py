"""Video Swin Transformer with Kinetics-pretrained weights from torchvision."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import video


class VideoSwin(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        weights = video.Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        self.backbone = video.swin3d_t(weights=weights)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input arrives as (B, T, C, H, W); torchvision expects (B, C, T, H, W).
        return self.backbone(x.permute(0, 2, 1, 3, 4))

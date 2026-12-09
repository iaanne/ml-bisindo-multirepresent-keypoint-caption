"""Image backbone per frame followed by a bidirectional LSTM."""

from __future__ import annotations

import torch
import torch.nn as nn
import timm


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=1)
        return (x * weights).sum(dim=1)


class CNNBilSTM(nn.Module):
    def __init__(
        self, num_classes: int, pretrained: bool = True, hidden: int = 256,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            "resnet18", pretrained=pretrained, num_classes=0, features_only=False
        )
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
        feature_dim = self.backbone.num_features
        self.lstm = nn.LSTM(
            feature_dim, hidden, batch_first=True, bidirectional=True
        )
        self.pool = AttentionPool(hidden * 2)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(hidden * 2, num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames = x.shape[:2]
        features = self.backbone(x.reshape(batch * frames, *x.shape[2:]))
        features = features.reshape(batch, frames, -1)
        encoded, _ = self.lstm(features)
        return self.head(self.dropout(self.pool(encoded)))

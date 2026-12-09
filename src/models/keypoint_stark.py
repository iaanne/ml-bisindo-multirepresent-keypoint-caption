"""Keypoint STARK adaptation: unified spatial and temporal attention encoder."""

from __future__ import annotations

import torch
import torch.nn as nn


class SpatialTemporalBlock(nn.Module):
    def __init__(self, dim: int, joints: int, frames: int, heads: int = 4):
        super().__init__()
        self.joints = joints
        self.frames = frames
        self.spatial_pos = nn.Parameter(torch.zeros(1, joints, dim))
        self.temporal_pos = nn.Parameter(torch.zeros(1, frames, dim))
        self.spatial_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.temporal_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, joints, dim = x.shape
        spatial_input = x.reshape(batch * frames, joints, dim) + self.spatial_pos
        attended, _ = self.spatial_attn(spatial_input, spatial_input, spatial_input)
        x = self.norm1(x + attended.reshape(batch, frames, joints, dim))

        temporal_input = x.permute(0, 2, 1, 3).reshape(
            batch * joints, frames, dim
        ) + self.temporal_pos
        attended, _ = self.temporal_attn(temporal_input, temporal_input, temporal_input)
        attended = attended.reshape(batch, joints, frames, dim).permute(0, 2, 1, 3)
        x = self.norm2(x + attended)
        return self.norm3(x + self.ffn(x))


class STARK(nn.Module):
    def __init__(
        self,
        num_classes: int,
        joints: int = 42,
        frames: int = 16,
        input_dim: int = 7,
        dim: int = 128,
        depth: int = 2,
        heads: int = 4,
    ):
        super().__init__()
        self.projection = nn.Linear(input_dim, dim)
        self.blocks = nn.ModuleList(
            [SpatialTemporalBlock(dim, joints, frames, heads) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.1), nn.Linear(dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.projection(x)
        for block in self.blocks:
            features = block(features)
        features = features.mean(dim=2).mean(dim=1)
        return self.head(features)

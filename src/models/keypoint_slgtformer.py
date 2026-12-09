"""SLGTformer adaptation with relative graph bias and twin temporal attention."""

from __future__ import annotations

import torch
import torch.nn as nn


class TwinAttentionBlock(nn.Module):
    def __init__(self, dim: int, joints: int, frames: int, heads: int = 4, window: int = 4):
        super().__init__()
        self.joints = joints
        self.frames = frames
        self.window = window
        self.relative_bias = nn.Parameter(torch.zeros(joints, joints))
        self.spatial_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.global_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.local_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_spatial = nn.LayerNorm(dim)
        self.norm_temporal = nn.LayerNorm(dim)
        self.temporal_fuse = nn.Linear(dim * 2, dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, joints, dim = x.shape
        spatial_input = x.reshape(batch * frames, joints, dim)
        attended, _ = self.spatial_attn(
            spatial_input, spatial_input, spatial_input,
            attn_mask=self.relative_bias,
        )
        x = self.norm_spatial(x + attended.reshape(batch, frames, joints, dim))

        temporal_input = x.permute(0, 2, 1, 3).reshape(batch * joints, frames, dim)
        global_out, _ = self.global_attn(temporal_input, temporal_input, temporal_input)

        padded = ((self.window - frames % self.window) % self.window)
        if padded:
            temporal_input = torch.nn.functional.pad(temporal_input, (0, 0, 0, padded))
        grouped = temporal_input.reshape(batch * joints, -1, self.window, dim)
        local_out, _ = self.local_attn(
            grouped.reshape(-1, self.window, dim),
            grouped.reshape(-1, self.window, dim),
            grouped.reshape(-1, self.window, dim),
        )
        local_out = local_out.reshape(batch * joints, -1, self.window, dim)
        local_out = local_out[:, :frames].reshape(batch * joints, frames, dim)

        twin = self.temporal_fuse(torch.cat([global_out, local_out], dim=-1))
        twin = twin.reshape(batch, joints, frames, dim).permute(0, 2, 1, 3)
        x = self.norm_temporal(x + twin)
        return self.norm_out(x + self.ffn(x))


class SLGTformer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        joints: int = 42,
        frames: int = 16,
        input_dim: int = 7,
        dim: int = 128,
        depth: int = 2,
        heads: int = 4,
        window: int = 4,
    ):
        super().__init__()
        self.projection = nn.Linear(input_dim, dim)
        self.blocks = nn.ModuleList(
            [TwinAttentionBlock(dim, joints, frames, heads, window) for _ in range(depth)]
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

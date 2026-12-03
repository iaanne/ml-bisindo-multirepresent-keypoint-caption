"""Definisi 6 arsitektur — SALINAN dari notebook Section 9-14.

PENTING: struktur kelas harus identik dengan notebook saat training,
kalau tidak `load_state_dict` akan gagal.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import models

from config import NUM_CLASSES, HAND_DIM, MAX_FRAMES


class CNN3D(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv3d(3, 32, (3, 3, 3), padding=1), nn.BatchNorm3d(32), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, (3, 3, 3), padding=1), nn.BatchNorm3d(64), nn.ReLU(),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(64, 128, (3, 3, 3), padding=1), nn.BatchNorm3d(128), nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 4, 4)),
        )
        self.clf = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1, 3, 4)
        return self.clf(self.enc(x))


class CNNBiLSTM(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, hidden=256, nlayers=2):
        super().__init__()
        eff = models.efficientnet_b0(weights="IMAGENET1K_V1")
        self.cnn = nn.Sequential(*list(eff.children())[:-1])
        self.cnn_dim = 1280
        self.bilstm = nn.LSTM(
            self.cnn_dim, hidden, nlayers,
            batch_first=True, bidirectional=True, dropout=0.3,
        )
        self.clf = nn.Sequential(
            nn.Linear(hidden * 2, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = self.cnn(x.view(B * T, C, H, W)).squeeze(-1).squeeze(-1)
        x = x.view(B, T, self.cnn_dim)
        x, _ = self.bilstm(x)
        return self.clf(x[:, -1, :])


class VideoSwinTransformer(nn.Module):
    """Nama bersejarah: sebenarnya ViT-B/16 + temporal attention."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
        self.feat_dim = self.vit.num_features
        self.temp_attn = nn.MultiheadAttention(
            self.feat_dim, num_heads=8, batch_first=True, dropout=0.1
        )
        self.clf = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.Linear(self.feat_dim, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = self.vit(x.view(B * T, C, H, W)).view(B, T, self.feat_dim)
        x, _ = self.temp_attn(x, x, x)
        return self.clf(x.mean(dim=1))


class BiLSTMCTC(nn.Module):
    def __init__(self, input_dim=HAND_DIM, hidden=128, nlayers=2, num_classes=NUM_CLASSES):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_dim, hidden, nlayers,
            batch_first=True, bidirectional=True, dropout=0.3,
        )
        self.fc = nn.Linear(hidden * 2, num_classes + 1)  # +1 blank

    def forward(self, x):
        x, _ = self.bilstm(x)
        return self.fc(x)


class STARK(nn.Module):
    def __init__(self, input_dim=HAND_DIM, d_model=128, nhead=4, nlayers=3,
                 num_classes=NUM_CLASSES):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, MAX_FRAMES, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=0.1, batch_first=True
        )
        self.tf = nn.TransformerEncoder(enc, num_layers=nlayers)
        self.clf = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x):
        x = self.proj(x) + self.pos_enc
        x = self.tf(x)
        return self.clf(x.mean(dim=1))


class SLGTformer(nn.Module):
    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]

    def __init__(self, n_joints=21, coord_dim=3, d_model=64, nhead=4, nlayers=3,
                 num_classes=NUM_CLASSES):
        super().__init__()
        base = torch.zeros(n_joints, n_joints)
        for i, j in self.CONNECTIONS:
            base[i, j] = base[j, i] = 1.0
        base += torch.eye(n_joints)
        base = base / base.sum(1, keepdim=True).clamp(min=1)
        adj = torch.zeros(2 * n_joints, 2 * n_joints)
        adj[:n_joints, :n_joints] = base
        adj[n_joints:, n_joints:] = base
        self.register_buffer("adj", adj)
        self.joints = 2 * n_joints
        self.joint_proj = nn.Linear(coord_dim, d_model)
        self.gcn = nn.Linear(d_model, d_model)
        dim = d_model * self.joints
        enc = nn.TransformerEncoderLayer(
            dim, nhead=nhead, dim_feedforward=512, dropout=0.1, batch_first=True
        )
        self.temp_tf = nn.TransformerEncoder(enc, num_layers=nlayers)
        self.clf = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        B, T, _ = x.shape
        x = x.view(B, T, self.joints, 3)
        x = self.joint_proj(x)
        x = F.relu(self.gcn(torch.einsum("ij,btjd->btid", self.adj, x)))
        x = x.view(B, T, -1)
        x = self.temp_tf(x)
        return self.clf(x.mean(dim=1))


BUILDERS = {
    "3DCNN": CNN3D,
    "CNN_BiLSTM": CNNBiLSTM,
    "VideoSwin": VideoSwinTransformer,
    "BiLSTM_CTC": BiLSTMCTC,
    "STARK": STARK,
    "SLGTformer": SLGTformer,
}


def build_model(name):
    if name not in BUILDERS:
        raise KeyError("Model tidak dikenal: %s" % name)
    return BUILDERS[name]()

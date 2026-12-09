# Dibuat otomatis oleh notebook bisindo_pipeline_v2.
NUM_CLASSES = 46
HAND_DIM = 126
MAX_FRAMES = 16
N_JOINTS = 21
N_HANDS = 2


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _video_weights_r3d():
    try:
        return models.video.R3D_18_Weights.KINETICS400_V1
    except Exception:
        return None


def _video_weights_swin():
    try:
        return models.video.Swin3D_T_Weights.KINETICS400_V1
    except Exception:
        return None


class R3D18(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        try:
            self.backbone = models.video.r3d_18(weights=_video_weights_r3d())
        except Exception as exc:
            print("R3D-18 tanpa bobot pretrained:", exc)
            self.backbone = models.video.r3d_18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x.permute(0, 2, 1, 3, 4))


class CNNBiLSTM(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, hidden=256, nlayers=2):
        super().__init__()
        try:
            backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except Exception:
            backbone = models.resnet18(weights=None)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])
        self.feat_dim = 512
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.bilstm = nn.LSTM(self.feat_dim, hidden, nlayers, batch_first=True,
                              bidirectional=True, dropout=0.3)
        self.attn = nn.Linear(hidden * 2, 1)
        self.clf = nn.Sequential(nn.Linear(hidden * 2, 128), nn.ReLU(),
                                 nn.Dropout(0.4), nn.Linear(128, num_classes))

    def forward(self, x):
        B, T, C, H, W = x.shape
        feats = self.cnn(x.view(B * T, C, H, W))
        feats = self.pool(feats).flatten(1).view(B, T, self.feat_dim)
        out, _ = self.bilstm(feats)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1).unsqueeze(-1)
        return self.clf((out * w).sum(dim=1))


class VideoSwin(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        if not hasattr(models.video, "swin3d_t"):
            raise RuntimeError(
                "torchvision ini tidak punya swin3d_t. Lewati VideoSwin atau upgrade torchvision.")
        try:
            self.backbone = models.video.swin3d_t(weights=_video_weights_swin())
        except Exception as exc:
            print("Swin3D-T tanpa bobot pretrained:", exc)
            self.backbone = models.video.swin3d_t(weights=None)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x.permute(0, 2, 1, 3, 4))


class BiLSTMCTC(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, input_dim=HAND_DIM, hidden=128, nlayers=2):
        super().__init__()
        self.bilstm = nn.LSTM(input_dim, hidden, nlayers, batch_first=True,
                              bidirectional=True, dropout=0.3)
        self.fc = nn.Linear(hidden * 2, num_classes + 1)

    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.fc(out)


class STARK(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, input_dim=HAND_DIM, d_model=128,
                 nhead=4, nlayers=3, max_frames=MAX_FRAMES):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_frames, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256,
                                         dropout=0.1, batch_first=True,
                                         norm_first=True)
        self.tf = nn.TransformerEncoder(enc, num_layers=nlayers)
        self.clf = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x):
        x = self.proj(x)
        x = x + self.pos[:, : x.size(1)]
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

    def __init__(self, num_classes=NUM_CLASSES, n_joints=N_JOINTS, n_hands=N_HANDS,
                 d_model=64, nhead=4, nlayers=3, max_frames=MAX_FRAMES):
        super().__init__()
        base = torch.zeros(n_joints, n_joints)
        for i, j in self.CONNECTIONS:
            base[i, j] = base[j, i] = 1.0
        base += torch.eye(n_joints)
        base = base / base.sum(1, keepdim=True).clamp(min=1)
        adj = torch.zeros(n_hands * n_joints, n_hands * n_joints)
        for h in range(n_hands):
            adj[h * n_joints:(h + 1) * n_joints, h * n_joints:(h + 1) * n_joints] = base
        self.register_buffer("adj", adj)
        self.joints = n_hands * n_joints
        self.coord = nn.Linear(3, d_model)
        self.gcn = nn.Linear(d_model, d_model)
        self.time_pos = nn.Parameter(torch.randn(1, max_frames, 1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256,
                                         dropout=0.1, batch_first=True,
                                         norm_first=True)
        self.tf = nn.TransformerEncoder(enc, num_layers=nlayers)
        self.clf = nn.Sequential(nn.LayerNorm(d_model * 2),
                                 nn.Linear(d_model * 2, 256), nn.GELU(),
                                 nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        B, T, _ = x.shape
        x = x.view(B, T, self.joints, 3)
        x = self.coord(x)
        x = F.relu(self.gcn(torch.einsum("ij,btjd->btid", self.adj, x)))
        x = x + self.time_pos[:, :T]
        x = x.mean(dim=2)
        x = self.tf(x)
        return self.clf(torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=1))


MODEL_BUILDERS = {
    "3DCNN": R3D18,
    "CNN_BiLSTM": CNNBiLSTM,
    "VideoSwin": VideoSwin,
    "BiLSTM_CTC": BiLSTMCTC,
    "STARK": STARK,
    "SLGTformer": SLGTformer,
}
MODEL_KIND = {
    "3DCNN": ("frame", "cls"),
    "CNN_BiLSTM": ("frame", "cls"),
    "VideoSwin": ("frame", "cls"),
    "BiLSTM_CTC": ("keypoint", "ctc"),
    "STARK": ("keypoint", "cls"),
    "SLGTformer": ("keypoint", "cls"),
}


def build_model(name):
    if name not in MODEL_BUILDERS:
        raise KeyError("Model tidak dikenal: %s" % name)
    return MODEL_BUILDERS[name]()

"""Central registry for the six benchmark models."""

from __future__ import annotations

import torch.nn as nn

from src.models.keypoint_bilstm_ctc import BiLSTMCTC
from src.models.keypoint_slgtformer import SLGTformer
from src.models.keypoint_stark import STARK
from src.models.raw_3dcnn import Raw3DCNN
from src.models.raw_cnn_bilstm import CNNBilSTM
from src.models.raw_video_swin import VideoSwin

RAW_MODELS = ["r3d_18", "cnn_bilstm", "video_swin"]
KEYPOINT_MODELS = ["bilstm_ctc", "stark", "slgtformer"]
ALL_MODELS = RAW_MODELS + KEYPOINT_MODELS

MODALITY = {
    "r3d_18": "frame",
    "cnn_bilstm": "frame",
    "video_swin": "frame",
    "bilstm_ctc": "keypoint",
    "stark": "keypoint",
    "slgtformer": "keypoint",
}


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "r3d_18":
        return Raw3DCNN(num_classes, pretrained=pretrained)
    if name == "cnn_bilstm":
        return CNNBilSTM(
            num_classes, pretrained=pretrained, hidden=128, freeze_backbone=True
        )
    if name == "video_swin":
        return VideoSwin(num_classes, pretrained=pretrained)
    if name == "bilstm_ctc":
        return BiLSTMCTC(num_classes)
    if name == "stark":
        return STARK(num_classes)
    if name == "slgtformer":
        return SLGTformer(num_classes)
    raise ValueError(f"Unknown model: {name}")

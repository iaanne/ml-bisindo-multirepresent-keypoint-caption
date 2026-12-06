"""Konfigurasi bersama untuk deployment lokal BISINDO."""
from pathlib import Path
import json

BASE = Path(__file__).resolve().parent
_MERGED = BASE / "deploy_bundle_merged"
BUNDLE = _MERGED if _MERGED.exists() else (BASE / "deploy_bundle")


def _read(name, default):
    path = BUNDLE / name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


LABEL_MAP = _read("label_map.json", {})
PREPROC = _read("preprocess_config.json", {})
META = _read("deploy_meta.json", {})

CLASSES = LABEL_MAP.get("classes", [])
NUM_CLASSES = int(LABEL_MAP.get("num_classes", len(CLASSES) or 46))
HAND_DIM = int(LABEL_MAP.get("hand_dim", PREPROC.get("hand_dim", 126)))
MAX_FRAMES = int(LABEL_MAP.get("max_frames", PREPROC.get("max_frames", 16)))
IMG_SIZE = int(LABEL_MAP.get("img_size", PREPROC.get("img_size", 224)))
LABEL_TO_IDX = LABEL_MAP.get("label_to_idx", {})
IDX_TO_LABEL = {int(k): v for k, v in LABEL_MAP.get("idx_to_label", {}).items()}

FRAME_MODELS = ["3DCNN", "CNN_BiLSTM", "VideoSwin"]
KP_MODELS = ["BiLSTM_CTC", "STARK", "SLGTformer"]

try:
    import torch

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:  # pragma: no cover
    DEVICE = "cpu"


def bundle_ready():
    return (BUNDLE / "label_map.json").exists() and (BUNDLE / "deploy_meta.json").exists()

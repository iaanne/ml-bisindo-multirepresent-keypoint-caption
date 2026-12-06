"""Load .pth, inference per mode, late fusion soft voting, debounce."""
import sys
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from config import BUNDLE, CLASSES, DEVICE, FRAME_MODELS, IDX_TO_LABEL, KP_MODELS, META, NUM_CLASSES

# Pakai model_arch.py dari deploy_bundle kalau ada, supaya cocok dengan bobot yang diekspor.
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))
from model_arch import build_model


@lru_cache(maxsize=None)
def load_model(name):
    path = BUNDLE / ("model_%s.pth" % name)
    if not path.exists():
        raise FileNotFoundError("Bobot tidak ditemukan: %s" % path)
    model = build_model(name).to(DEVICE)
    state = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def _softmax(logits, kind):
    if kind == "ctc":
        p = F.softmax(logits, dim=2)[:, :, :NUM_CLASSES].sum(dim=1)
        return p / p.sum(dim=1, keepdim=True).clamp(min=1e-9)
    return F.softmax(logits, dim=1)


@torch.no_grad()
def probs_from_model(name, frame_tensor=None, kp_tensor=None):
    kind = "ctc" if name == "BiLSTM_CTC" else ("frame" if name in FRAME_MODELS else "keypoint")
    model = load_model(name)
    x = frame_tensor.to(DEVICE) if kind == "frame" else kp_tensor.to(DEVICE)
    if x is None:
        raise ValueError("Input untuk %s tidak tersedia" % name)
    logits = model(x)
    return _softmax(logits, kind).cpu().numpy()[0]


def topk(probs, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [(IDX_TO_LABEL.get(int(i), str(i)), float(probs[i])) for i in order]


def fuse(probs_list, weights=None):
    if weights is None:
        weights = META.get("fusion_weights", {"frame": 0.5, "keypoint": 0.5})
    w = [float(weights.get("frame", 0.5)), float(weights.get("keypoint", 0.5))]
    total = sum(w) or 1.0
    out = np.zeros_like(probs_list[0], dtype=np.float64)
    for p, wi in zip(probs_list, w):
        out += p * wi
    return out / total


def predict(mode, frame_names, kp_names, frame_tensor=None, kp_tensor=None):
    """mode: 'frame' | 'keypoint' | 'fusion'. return (probs, info)."""
    probs_by_type = {}
    if mode in ("frame", "fusion"):
        ps = [probs_from_model(n, frame_tensor=frame_tensor) for n in frame_names]
        probs_by_type["frame"] = fuse(ps, {"frame": 1, "keypoint": 0}) if len(ps) > 1 else ps[0]
    if mode in ("keypoint", "fusion"):
        ps = [probs_from_model(n, kp_tensor=kp_tensor) for n in kp_names]
        probs_by_type["keypoint"] = fuse(ps, {"frame": 1, "keypoint": 0}) if len(ps) > 1 else ps[0]
    if mode == "fusion":
        final = fuse([probs_by_type["frame"], probs_by_type["keypoint"]])
    else:
        final = probs_by_type[mode]
    return final, probs_by_type


class Debouncer:
    """Output hanya berubah setelah N prediksi berturut-turut sama (E->B fix)."""

    def __init__(self, window=3):
        self.window = window
        self._last = None
        self._count = 0

    def update(self, label):
        if label == self._last:
            self._count += 1
        else:
            self._last = label
            self._count = 1
        return self._last if self._count >= self.window else None

    def reset(self):
        self._last, self._count = None, 0


def available_models():
    return {
        "frame": [n for n in META.get("trained_models", FRAME_MODELS + KP_MODELS) if n in FRAME_MODELS],
        "keypoint": [n for n in META.get("trained_models", FRAME_MODELS + KP_MODELS) if n in KP_MODELS],
    }

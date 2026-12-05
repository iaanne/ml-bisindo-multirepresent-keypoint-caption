"""Backend FastAPI untuk deployment lokal BISINDO (Phase 2).

Jalankan dari folder deployment/:
    uvicorn server:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import base64
import json
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import (
    BUNDLE,
    DEVICE,
    FRAME_MODELS,
    IDX_TO_LABEL,
    KP_MODELS,
    MAX_FRAMES,
    META,
    bundle_ready,
)
from inference import Debouncer, available_models, predict, topk
from preprocess_runtime import FLIP_WEBCAM, FrameBuffer, HandExtractor

MODEL_SPECS = [
    {"name": "3DCNN", "kind": "frame", "arch": "3D convolutional"},
    {"name": "CNN_BiLSTM", "kind": "frame", "arch": "CNN + BiLSTM"},
    {"name": "VideoSwin", "kind": "frame", "arch": "Video Swin Transformer"},
    {"name": "BiLSTM_CTC", "kind": "keypoint", "arch": "BiLSTM + CTC"},
    {"name": "STARK", "kind": "keypoint", "arch": "Spatio-temporal transformer"},
    {"name": "SLGTformer", "kind": "keypoint", "arch": "Sign language graph transformer"},
]

app = FastAPI(title="BISINDO Local Inference API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _installed_models() -> list[str]:
    if not BUNDLE.exists():
        return []
    return [
        name
        for name in FRAME_MODELS + KP_MODELS
        if (BUNDLE / f"model_{name}.pth").exists()
    ]


def _normalize_eval_rows(results: dict[str, Any]) -> dict[str, Any]:
    """Pastikan accuracy tersimpan sebagai fraksi (0-1), bukan persen."""
    rows: dict[str, Any] = {}
    for name, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        row = dict(metrics)
        acc = row.get("accuracy")
        if isinstance(acc, (int, float)) and acc > 1:
            row["accuracy"] = acc / 100.0
        rows[name] = row
    return rows


def _load_eval_metrics() -> dict[str, Any]:
    for candidate in ("eval_metrics.json", "metrics.json", "model_metrics.json"):
        path = BUNDLE / candidate
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return {}

    # Bundle hasil Kaggle hanya membawa deploy_meta.json; metrik ada di "results".
    results = META.get("results") if isinstance(META, dict) else None
    if isinstance(results, dict) and results:
        return {
            "source": "deploy_meta.json::results",
            "fold": META.get("fold", 0),
            "test_subject": META.get("test_subject", "ian"),
            "models": _normalize_eval_rows(results),
        }
    return {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decode_frame(data_url_or_b64: str) -> np.ndarray | None:
    payload = data_url_or_b64.split(",", 1)[1] if "," in data_url_or_b64 else data_url_or_b64
    try:
        raw = base64.b64decode(payload)
        arr = np.frombuffer(raw, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _hand_backend() -> str:
    try:
        import mediapipe as mp
    except Exception as exc:  # pragma: no cover - hanya diagnostik
        return f"error: {type(exc).__name__}: {exc}"
    return "solutions" if hasattr(mp, "solutions") else "tasks"


@app.get("/api/health")
def health() -> dict[str, Any]:
    installed = _installed_models()
    asset = Path(__file__).resolve().parent / "assets" / "hand_landmarker.task"
    return {
        "backend": "ok",
        "bundle_ready": bundle_ready(),
        "models_loaded": len(installed),
        "installed_models": installed,
        "available": available_models(),
        "device": str(DEVICE),
        "hand_backend": _hand_backend(),
        "hand_task_asset": asset.is_file(),
        "fold": META.get("fold", 0),
        "test_subject": META.get("test_subject", "ian"),
    }


@app.get("/api/models")
def models_endpoint() -> dict[str, Any]:
    installed = set(_installed_models())
    eval_data = _load_eval_metrics()
    eval_models = eval_data.get("models", eval_data) if isinstance(eval_data, dict) else {}

    rows = []
    for spec in MODEL_SPECS:
        name = spec["name"]
        m = eval_models.get(name, {}) if isinstance(eval_models, dict) else {}
        rows.append(
            {
                "name": name,
                "kind": spec["kind"],
                "arch": spec["arch"],
                "available": name in installed,
                "params": m.get("params"),
                "macro_f1": m.get("macro_f1"),
                "accuracy": m.get("accuracy"),
                "median_latency_ms": m.get("median_latency_ms"),
                "fold": m.get("fold", META.get("fold", 0)),
                "test_subject": m.get("test_subject", META.get("test_subject", "ian")),
            }
        )

    return {
        "bundle_ready": bundle_ready(),
        "fold": META.get("fold", 0),
        "test_subject": META.get("test_subject", "ian"),
        "source": eval_data.get("source") if isinstance(eval_data, dict) else None,
        "models": rows,
    }


class SessionPipeline:
    """State per-koneksi WebSocket: buffer, debouncer, dan statistik latency."""

    def __init__(self) -> None:
        self.extractor: HandExtractor | None = None
        self.buffer = FrameBuffer(max_frames=MAX_FRAMES, step=2)
        self.debouncer = Debouncer(window=3)
        self.recent_hands: deque[int] = deque(maxlen=4)
        self.total_history: deque[float] = deque(maxlen=120)
        self.last_hands = -1
        self.last_mode = "fusion"
        self.last_ts = time.perf_counter()
        self.fps = 0.0

    def ensure_extractor(self) -> HandExtractor | None:
        if self.extractor is None:
            try:
                self.extractor = HandExtractor()
            except Exception:
                self.extractor = None
        return self.extractor

    def reset(self) -> None:
        self.buffer.reset()
        self.debouncer.reset()
        self.recent_hands.clear()
        self.last_hands = -1

    def close(self) -> None:
        if self.extractor is not None:
            try:
                self.extractor.close()
            except Exception:
                pass
            self.extractor = None

    def process_message(self, msg: dict[str, Any]) -> dict[str, Any]:
        t_start = time.perf_counter()
        dt = max(t_start - self.last_ts, 1e-3)
        self.last_ts = t_start
        inst_fps = min(60.0, 1.0 / dt)
        self.fps = inst_fps if self.fps == 0.0 else (0.8 * self.fps + 0.2 * inst_fps)

        mode = str(msg.get("mode", "fusion"))
        if mode not in ("frame", "keypoint", "fusion"):
            mode = "fusion"
        frame_model = str(msg.get("frameModel", META.get("best_frame_model", "CNN_BiLSTM")))
        keypoint_model = str(msg.get("keypointModel", META.get("best_kp_model", "STARK")))
        debounce_n = max(2, min(5, int(msg.get("debounce", 3))))
        threshold_enabled = bool(msg.get("thresholdEnabled", False))
        threshold = float(msg.get("threshold", 0.55))

        if mode != self.last_mode:
            self.last_mode = mode
            self.debouncer.reset()
        if self.debouncer.window != debounce_n:
            self.debouncer.window = debounce_n

        frame_b64 = msg.get("frame")
        frame = _decode_frame(frame_b64) if isinstance(frame_b64, str) else None
        if frame is None:
            return self._build_response(
                mode=mode,
                frame_model=frame_model,
                keypoint_model=keypoint_model,
                state="waiting",
                sign=None,
                alternatives=[],
                parts={},
                hands=0,
                landmarks=[],
                size="0×0",
                preprocess_ms=None,
                inference_ms=None,
                fusion_ms=None,
                total_ms=round((time.perf_counter() - t_start) * 1000, 1),
                model_missing=None,
            )

        h, w = frame.shape[:2]
        size_str = f"{w}×{h}"

        t_pre0 = time.perf_counter()
        extractor = self.ensure_extractor()
        if extractor is not None:
            pose, box, n_hands, landmarks = extractor.process_with_landmarks(frame)
        else:
            pose, box, n_hands, landmarks = None, None, 0, []

        self.buffer.append(frame, pose, box, flip=FLIP_WEBCAM)
        self.recent_hands.append(n_hands)
        buf_count = min(MAX_FRAMES, len(self.buffer.items))
        has_recent_hands = any(c > 0 for c in self.recent_hands)

        if n_hands != self.last_hands:
            self.last_hands = n_hands
            self.debouncer.reset()

        preprocess_ms = round((time.perf_counter() - t_pre0) * 1000, 1)

        if not bundle_ready():
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return self._build_response(
                mode=mode,
                frame_model=frame_model,
                keypoint_model=keypoint_model,
                state="waiting",
                sign=None,
                alternatives=[],
                parts={},
                hands=n_hands,
                landmarks=landmarks,
                size=size_str,
                preprocess_ms=preprocess_ms,
                inference_ms=None,
                fusion_ms=None,
                total_ms=total_ms,
                model_missing=None,
            )

        gate = buf_count >= MAX_FRAMES and has_recent_hands
        if not gate:
            self.debouncer.reset()
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return self._build_response(
                mode=mode,
                frame_model=frame_model,
                keypoint_model=keypoint_model,
                state="waiting",
                sign=None,
                alternatives=[],
                parts={},
                hands=n_hands,
                landmarks=landmarks,
                size=size_str,
                preprocess_ms=preprocess_ms,
                inference_ms=None,
                fusion_ms=None,
                total_ms=total_ms,
                model_missing=None,
            )

        frame_names = [frame_model] if mode in ("frame", "fusion") else []
        kp_names = [keypoint_model] if mode in ("keypoint", "fusion") else []

        try:
            ft = self.buffer.frames_tensor() if mode in ("frame", "fusion") else None
            kt = self.buffer.keypoint_tensor() if mode in ("keypoint", "fusion") else None
            t_inf0 = time.perf_counter()
            probs, by_type = predict(mode, frame_names, kp_names, ft, kt)
            t_inf1 = time.perf_counter()
            inference_ms = round((t_inf1 - t_inf0) * 1000, 1)
            fusion_ms = 1.0 if mode == "fusion" else None
        except FileNotFoundError as exc:
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return self._build_response(
                mode=mode,
                frame_model=frame_model,
                keypoint_model=keypoint_model,
                state="waiting",
                sign=None,
                alternatives=[],
                parts={},
                hands=n_hands,
                landmarks=landmarks,
                size=size_str,
                preprocess_ms=preprocess_ms,
                inference_ms=None,
                fusion_ms=None,
                total_ms=total_ms,
                model_missing=str(exc),
            )

        top3 = topk(probs, k=3)
        top_label, top_conf = top3[0]
        second_conf = top3[1][1] if len(top3) > 1 else 0.0
        margin = max(0.0, float(top_conf - second_conf))
        threshold_ok = (not threshold_enabled) or (top_conf >= threshold)

        if threshold_ok:
            stable_label = self.debouncer.update(top_label)
        else:
            self.debouncer.reset()
            stable_label = None

        state = "stable" if stable_label is not None else "tentative"
        sign_label = stable_label or top_label

        parts: dict[str, Any] = {}
        if "frame" in by_type:
            fp = by_type["frame"]
            f_idx = int(fp.argmax())
            parts["frame"] = {
                "label": IDX_TO_LABEL.get(f_idx, str(f_idx)),
                "p": round(float(fp[f_idx]), 4),
            }
        if "keypoint" in by_type:
            kp = by_type["keypoint"]
            k_idx = int(kp.argmax())
            parts["keypoint"] = {
                "label": IDX_TO_LABEL.get(k_idx, str(k_idx)),
                "p": round(float(kp[k_idx]), 4),
            }

        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        self.total_history.append(total_ms)

        return self._build_response(
            mode=mode,
            frame_model=frame_model,
            keypoint_model=keypoint_model,
            state=state,
            sign={
                "label": sign_label,
                "confidence": round(float(top_conf), 4),
                "margin": round(margin, 4),
            },
            alternatives=[{"label": lbl, "p": round(float(p), 4)} for lbl, p in top3],
            parts=parts,
            hands=n_hands,
            landmarks=landmarks,
            size=size_str,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            fusion_ms=fusion_ms,
            total_ms=total_ms,
            model_missing=None,
        )

    def _build_response(
        self,
        *,
        mode: str,
        frame_model: str,
        keypoint_model: str,
        state: str,
        sign: dict[str, Any] | None,
        alternatives: list[dict[str, Any]],
        parts: dict[str, Any],
        hands: int,
        landmarks: list[list[list[float]]],
        size: str,
        preprocess_ms: float | None,
        inference_ms: float | None,
        fusion_ms: float | None,
        total_ms: float | None,
        model_missing: str | None,
    ) -> dict[str, Any]:
        installed = _installed_models()
        weights = (
            {"frame": 1.0, "keypoint": 0.0}
            if mode == "frame"
            else {"frame": 0.0, "keypoint": 1.0}
            if mode == "keypoint"
            else META.get("fusion_weights", {"frame": 0.5, "keypoint": 0.5})
        )
        p50 = round(float(np.percentile(self.total_history, 50)), 1) if self.total_history else None
        p95 = round(float(np.percentile(self.total_history, 95)), 1) if self.total_history else None

        return {
            "ts": _now_iso(),
            "mode": mode,
            "state": state,
            "sign": sign,
            "alternatives": alternatives,
            "parts": parts,
            "models": {
                "frame": frame_model,
                "keypoint": keypoint_model,
                "weights": weights,
            },
            "input": {
                "hands": hands,
                "buffer": min(MAX_FRAMES, len(self.buffer.items)),
                "fps": round(self.fps, 1),
                "size": size,
            },
            "landmarks": landmarks,
            "latency": {
                "preprocess": preprocess_ms,
                "inference": inference_ms,
                "fusion": fusion_ms,
                "total": total_ms,
                "p50": p50,
                "p95": p95,
            },
            "system": {
                "device": str(DEVICE),
                "backend": "ok",
                "models_loaded": len(installed),
                "bundle_ready": bundle_ready(),
                "model_missing": model_missing,
                "fold": META.get("fold", 0),
                "test_subject": META.get("test_subject", "ian"),
            },
        }


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket) -> None:
    await websocket.accept()
    pipeline = SessionPipeline()
    try:
        while True:
            msg = await websocket.receive_json()
            if isinstance(msg, dict) and msg.get("action") == "reset":
                pipeline.reset()
                await websocket.send_json({"type": "reset_ok"})
                continue
            if isinstance(msg, dict):
                resp = pipeline.process_message(msg)
                await websocket.send_json(resp)
    except WebSocketDisconnect:
        pass
    finally:
        pipeline.close()


DIST_DIR = Path(__file__).resolve().parent / "frontend" / "dist"
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")

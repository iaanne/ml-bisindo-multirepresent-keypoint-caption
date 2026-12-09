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
    BUNDLES,
    DEFAULT_FOLD,
    DEVICE,
    FRAME_MODELS,
    IDX_TO_LABEL,
    KP_MODELS,
    MAX_FRAMES,
    SUBJECTS,
    bundle_meta,
    bundle_models,
    bundle_path,
    bundle_ready,
    fold_fusion,
    fold_subject,
)
from inference import Debouncer, available_models, clear_models, fusion_weights, predict, topk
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


_active_fold: int | None = None


def _available_folds() -> list[int]:
    return sorted(BUNDLES) if BUNDLES else [DEFAULT_FOLD]


def active_fold() -> int:
    """Fold yang sedang dipakai. Bisa diganti lewat POST /api/fold."""
    global _active_fold
    folds = _available_folds()
    if _active_fold not in folds:
        _active_fold = DEFAULT_FOLD if DEFAULT_FOLD in folds else folds[0]
    return _active_fold


def set_active_fold(fold: int) -> int:
    global _active_fold
    if fold not in _available_folds():
        raise KeyError(fold)
    if fold != _active_fold:
        # Bobot fold lain tidak muat berdampingan di GPU kecil; muat ulang saat dipakai.
        clear_models()
    _active_fold = fold
    return fold


def _installed_models(fold: int | None = None) -> list[str]:
    fold = active_fold() if fold is None else fold
    return [name for name in FRAME_MODELS + KP_MODELS if name in bundle_models(fold)]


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


def _load_eval_metrics(fold: int | None = None) -> dict[str, Any]:
    fold = active_fold() if fold is None else fold
    base = bundle_path(fold)
    meta = bundle_meta(fold)
    for candidate in ("eval_metrics.json", "metrics.json", "model_metrics.json"):
        path = base / candidate
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return {}

    # Bundle hasil Kaggle hanya membawa deploy_meta.json; metrik ada di "results".
    results = meta.get("results") if isinstance(meta, dict) else None
    if isinstance(results, dict) and results:
        return {
            "source": "deploy_meta.json::results",
            "fold": meta.get("fold", fold),
            "test_subject": meta.get("test_subject", fold_subject(fold)),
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


def _fold_fusion(fold: int) -> dict[str, Any]:
    """Pasangan fusi untuk satu fold.

    Utamakan baris `fusion` yang ditulis notebook saat eksperimen.
    Kalau bundle lama tidak punya baris itu, ambil model frame dan keypoint
    dengan test_macro_f1 tertinggi di fold tersebut.
    """
    chosen = fold_fusion(fold)
    pair = chosen["fusion_pair"] or {}
    weights = chosen["fusion_weights"]
    if not pair.get("frame") or not pair.get("keypoint"):
        meta = bundle_meta(fold)
        model_folds = meta.get("model_folds") or {}
        frames = [(v.get("test_macro_f1") or 0.0, k) for k, v in model_folds.items() if k in FRAME_MODELS]
        kps = [(v.get("test_macro_f1") or 0.0, k) for k, v in model_folds.items() if k in KP_MODELS]
        if frames and kps:
            pair = {"frame": max(frames)[1], "keypoint": max(kps)[1]}
    if not weights:
        weights = {"frame": 0.5, "keypoint": 0.5}
    return {
        "fusion_pair": pair if pair.get("frame") and pair.get("keypoint") else None,
        "fusion_weights": weights,
    }


def _fold_summary(fold: int) -> dict[str, Any]:
    meta = bundle_meta(fold)
    available = fold in _available_folds()
    models = bundle_models(fold) if available else []
    return {
        "fold": fold,
        "subject": fold_subject(fold),
        "models": models,
        "model_count": len(models),
        "available": available and bool(models),
        **_fold_fusion(fold),
        "split_hash": meta.get("split_hash") if available else None,
        "created_at": meta.get("created_at") if available else None,
    }


@app.get("/api/folds")
def folds_endpoint() -> dict[str, Any]:
    # Semua subjek ditampilkan; yang bobotnya belum ada ditandai available=false
    # supaya dropdown jujur soal apa yang bisa dipakai.
    known = set(_available_folds())
    folds = []
    for fold in range(max(len(SUBJECTS), (max(known) + 1) if known else 0)):
        if fold in known or (fold_subject(fold) and fold < len(SUBJECTS)):
            folds.append(_fold_summary(fold))
    for fold in sorted(known):
        if all(item["fold"] != fold for item in folds):
            folds.append(_fold_summary(fold))
    folds.sort(key=lambda item: item["fold"])
    return {
        "active": active_fold(),
        "subjects": SUBJECTS,
        "folds": folds,
    }


@app.post("/api/fold")
async def select_fold(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        fold = int(payload.get("fold"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "fold harus angka", "active": active_fold()}
    try:
        set_active_fold(fold)
    except KeyError:
        return {
            "ok": False,
            "error": "bundle fold %s belum tersedia" % fold,
            "active": active_fold(),
            "available": _available_folds(),
        }
    return {"ok": True, "active": fold, "subject": fold_subject(fold), "models": bundle_models(fold)}


@app.get("/api/health")
def health() -> dict[str, Any]:
    fold = active_fold()
    installed = _installed_models(fold)
    asset = Path(__file__).resolve().parent / "assets" / "hand_landmarker.task"
    meta = bundle_meta(fold)
    return {
        "backend": "ok",
        "bundle_ready": bundle_ready(fold),
        "models_loaded": len(installed),
        "installed_models": installed,
        "available": available_models(fold),
        "device": str(DEVICE),
        "hand_backend": _hand_backend(),
        "hand_task_asset": asset.is_file(),
        "fold": fold,
        "test_subject": fold_subject(fold),
        "model_folds": meta.get("model_folds", {}),
        "folds": _available_folds(),
        "fusion_weights": fusion_weights(fold),
        "fusion_pair": _fold_fusion(fold)["fusion_pair"],
    }


@app.get("/api/models")
def models_endpoint(fold: int | None = None) -> dict[str, Any]:
    fold = active_fold() if fold is None else fold
    installed = set(_installed_models(fold))
    meta = bundle_meta(fold)
    eval_data = _load_eval_metrics(fold)
    eval_models = eval_data.get("models", eval_data) if isinstance(eval_data, dict) else {}

    rows = []
    for spec in MODEL_SPECS:
        name = spec["name"]
        m = eval_models.get(name, {}) if isinstance(eval_models, dict) else {}
        mf = (meta.get("model_folds") or {}).get(name, {})
        rows.append(
            {
                "name": name,
                "kind": spec["kind"],
                "arch": spec["arch"],
                "available": name in installed,
                "params": m.get("params"),
                # Bundle Kaggle hanya menyimpan test_macro_f1 di model_folds;
                # pakai itu supaya tabel per fold tidak kosong.
                "macro_f1": m.get("macro_f1", mf.get("test_macro_f1")),
                "accuracy": m.get("accuracy", mf.get("test_accuracy")),
                "median_latency_ms": m.get("median_latency_ms"),
                "fold": mf.get("fold", fold),
                "test_subject": mf.get("test_subject", fold_subject(fold)),
                "_score": mf.get("test_macro_f1", -1.0),
            }
        )

    # Model tersedia lebih dulu, diurutkan dari performa terbaik.
    rows.sort(key=lambda r: (not r["available"], -float(r.pop("_score") or -1.0)))

    return {
        "bundle_ready": bundle_ready(fold),
        "fold": fold,
        "test_subject": fold_subject(fold),
        "source": eval_data.get("source") if isinstance(eval_data, dict) else None,
        "fusion_pair": _fold_fusion(fold)["fusion_pair"],
        "fusion_weights": fusion_weights(fold),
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
        self.fold = active_fold()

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

        self.fold = active_fold()
        meta = bundle_meta(self.fold)
        mode = str(msg.get("mode", "fusion"))
        if mode not in ("frame", "keypoint", "fusion"):
            mode = "fusion"
        frame_model = str(msg.get("frameModel", meta.get("best_frame_model", "CNN_BiLSTM")))
        keypoint_model = str(msg.get("keypointModel", meta.get("best_kp_model", "STARK")))

        # Fallback: kalau model yang diminta tidak ada di bundle, pakai model
        # terpasang pertama pada cabang yang sama agar inferensi tetap jalan.
        installed = set(_installed_models(self.fold))
        if mode in ("frame", "fusion") and frame_model not in installed:
            fallback = [n for n in FRAME_MODELS if n in installed]
            if fallback:
                frame_model = fallback[0]
        if mode in ("keypoint", "fusion") and keypoint_model not in installed:
            fallback = [n for n in KP_MODELS if n in installed]
            if fallback:
                keypoint_model = fallback[0]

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

        if not bundle_ready(self.fold):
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
            probs, by_type = predict(mode, frame_names, kp_names, ft, kt, fold=self.fold)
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
        installed = _installed_models(self.fold)
        weights = (
            {"frame": 1.0, "keypoint": 0.0}
            if mode == "frame"
            else {"frame": 0.0, "keypoint": 1.0}
            if mode == "keypoint"
            else fusion_weights(self.fold)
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
                "bundle_ready": bundle_ready(self.fold),
                "model_missing": model_missing,
                "fold": self.fold,
                "test_subject": fold_subject(self.fold),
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

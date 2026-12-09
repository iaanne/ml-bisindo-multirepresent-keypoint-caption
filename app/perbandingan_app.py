"""Live side-by-side comparison of all six BISINDO models."""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.extract_frames import hand_crop  # noqa: E402
from src.data.video_io import crop_square  # noqa: E402
from src.models.factory import ALL_MODELS, MODALITY, build_model  # noqa: E402

st.set_page_config(page_title="Perbandingan Enam Model BISINDO", layout="wide")


def load_config() -> dict:
    with Path("configs/data.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def normalise(points: np.ndarray) -> np.ndarray:
    wrist = points[0]
    middle = points[9]
    scale = float(np.linalg.norm(wrist - middle)) or 1.0
    return (points - wrist) / scale


def extract_live_keypoints(rgb: np.ndarray, hands):
    xyz = np.zeros((2, 21, 3), dtype=np.float32)
    mask = np.zeros((2, 21), dtype=bool)
    result = hands.process(rgb)
    landmarks_out = result.multi_hand_landmarks or []
    if result.multi_hand_landmarks:
        labels = [
            entry.classification[0].label
            for entry in (result.multi_handedness or [])
        ]
        for index, landmarks in enumerate(result.multi_hand_landmarks[:2]):
            label = labels[index] if index < len(labels) else "Right"
            slot = 0 if label == "Left" else 1
            coords = np.array(
                [[point.x, point.y, point.z] for point in landmarks.landmark],
                dtype=np.float32,
            )
            xyz[slot] = normalise(coords)
            mask[slot] = True
    return xyz.reshape(42, 3), mask.reshape(42), landmarks_out


def live_boxes(landmarks) -> np.ndarray:
    box = np.zeros((2, 4), dtype=np.float32)
    for index, hand in enumerate(landmarks[:2]):
        points = np.array([[point.x, point.y] for point in hand.landmark])
        box[index] = [
            points[:, 0].min(), points[:, 1].min(),
            points[:, 0].max(), points[:, 1].max(),
        ]
    return box


def build_frame_tensor(frames, boxes, size: int) -> torch.Tensor:
    crops = [
        hand_crop(frame, box, size) if box is not None else crop_square(frame, size)
        for frame, box in zip(frames, boxes)
    ]
    stack = np.stack(crops).astype(np.float32) / 255.0
    tensor = torch.from_numpy(stack).permute(0, 3, 1, 2).contiguous()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def build_keypoint_tensor(records) -> torch.Tensor:
    xyz = np.stack([record[0] for record in records])
    mask = np.stack([record[1] for record in records]).astype(np.float32)
    velocity = np.zeros_like(xyz)
    velocity[1:] = xyz[1:] - xyz[:-1]
    features = np.concatenate([xyz, velocity, mask[..., None]], axis=-1)
    return torch.from_numpy(features).float().unsqueeze(0)


@torch.no_grad()
def predict(model, tensor: torch.Tensor, name: str, num_classes: int):
    started = time.perf_counter()
    logits = model(tensor.to(model.device))
    if name == "bilstm_ctc":
        scores = F.softmax(logits.float(), dim=-1)
        scores = scores[:, :, :num_classes].sum(dim=0)
    else:
        scores = F.softmax(logits.float(), dim=-1)
    probabilities = scores.squeeze(0).cpu().numpy()
    prediction = int(probabilities.argmax())
    latency = (time.perf_counter() - started) * 1000.0
    return prediction, float(probabilities[prediction]), latency


def load_models(config: dict, device: torch.device, num_classes: int):
    models = {}
    results_root = Path(config["paths"]["results"]) / "final"
    for name in ALL_MODELS:
        path = results_root / f"{name}.pth"
        if not path.exists():
            st.warning(f"Bobot belum ada: {path}. Jalankan scripts/train_final.py dulu.")
            continue
        model = build_model(name, num_classes).to(device)
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        model.device = device
        models[name] = model
    return models


def main() -> None:
    config = load_config()
    classes = config["classes"]
    num_classes = len(classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    st.title("Uji Satu Huruf: Perbandingan Enam Model")
    st.write(
        "Isyaratkan satu huruf selama 5 detik. Setelah itu hasil keenam model "
        "ditampilkan sekali dan ditahan sampai huruf sasaran diubah atau tombol "
        "Ulangi ditekan."
    )

    with st.sidebar:
        show_all = st.checkbox("Tampilkan 26 huruf", value=False)
        options = classes if show_all else classes[:10]
        target = st.selectbox("Huruf sasaran", options)
        running = st.checkbox("Aktifkan kamera", value=False, key="cam_banding")

    models = load_models(config, device, num_classes)
    st.sidebar.write(f"Model termuat: {len(models)} dari {len(ALL_MODELS)}")

    video_slot = st.empty()
    table_slot = st.empty()
    status_slot = st.empty()

    if "hasil_banding" not in st.session_state:
        st.session_state.hasil_banding = None
    if "sesi_target" not in st.session_state:
        st.session_state.sesi_target = None
    if "sesi_mulai" not in st.session_state:
        st.session_state.sesi_mulai = None
    if "sesi_selesai" not in st.session_state:
        st.session_state.sesi_selesai = False

    frames: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    keypoints: list[tuple[np.ndarray, np.ndarray]] = []
    frame_count = config["num_frames"]
    size = config["image_size"]
    hold_detik = 5.0

    def mulai_sesi() -> None:
        st.session_state.sesi_target = target
        st.session_state.sesi_mulai = datetime.now()
        st.session_state.sesi_selesai = False
        st.session_state.hasil_banding = None
        frames.clear()
        boxes.clear()
        keypoints.clear()
        table_slot.empty()

    if (
        st.session_state.sesi_mulai is None
        or st.session_state.sesi_target != target
    ):
        mulai_sesi()
    if st.sidebar.button("Ulangi pengujian"):
        mulai_sesi()

    if not running:
        st.info("Centang Aktifkan kamera untuk mulai.")
        if st.session_state.hasil_banding:
            table_slot.table(st.session_state.hasil_banding)
        return

    capture = cv2.VideoCapture(0)
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        while st.session_state.get("cam_banding", running):
            ok, frame = capture.read()
            if not ok:
                status_slot.warning("Kamera tidak terbaca.")
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            xyz, mask, landmarks = extract_live_keypoints(rgb, hands)
            frames.append(frame)
            boxes.append(live_boxes(landmarks))
            keypoints.append((xyz, mask))
            if len(frames) > frame_count:
                frames.pop(0)
                boxes.pop(0)
                keypoints.pop(0)

            overlay = frame.copy()
            for hand_landmarks in landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    overlay, hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                )

            elapsed = (datetime.now() - st.session_state.sesi_mulai).total_seconds()
            sisa = max(0.0, hold_detik - elapsed)

            if not st.session_state.sesi_selesai:
                if elapsed >= hold_detik:
                    if len(frames) >= frame_count and models:
                        rows = []
                        for name, model in models.items():
                            if MODALITY[name] == "frame":
                                tensor = build_frame_tensor(frames, boxes, size)
                            else:
                                tensor = build_keypoint_tensor(keypoints)
                            prediction, confidence, latency = predict(
                                model, tensor, name, num_classes
                            )
                            rows.append({
                                "model": name,
                                "cabang": "raw" if MODALITY[name] == "frame" else "keypoint",
                                "prediksi": classes[prediction],
                                "keyakinan": round(confidence, 3),
                                "benar": classes[prediction] == target,
                                "ms": round(latency, 1),
                            })
                        st.session_state.hasil_banding = rows
                        st.session_state.sesi_selesai = True
                        table_slot.table(rows)
                        status_slot.success("Hasil tersedia dan ditahan.")
                    else:
                        status_slot.warning("Frame belum cukup, lanjut mengumpulkan.")
                else:
                    status_slot.info(f"Mengumpulkan... {sisa:.1f} detik")

            hasil = st.session_state.hasil_banding or []
            mirrored = cv2.flip(overlay, 1)
            text_lines = [f"Target: {target}"]
            if st.session_state.sesi_selesai and hasil:
                text_lines.extend(
                    f"{row['model']}: {row['prediksi']} {row['keyakinan']:.2f}"
                    for row in hasil
                )
            else:
                text_lines.append(f"Mengumpulkan... {sisa:.1f} detik")
            for index, line in enumerate(text_lines[:8]):
                cv2.putText(
                    mirrored, line, (10, 26 + index * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
                )
            video_slot.image(
                mirrored, channels="BGR", use_container_width=True
            )

    finally:
        capture.release()
        hands.close()

    if st.button("Simpan hasil", key="simpan_banding"):
        results = st.session_state.hasil_banding or []
        output = Path(config["paths"]["results"]) / "hasil_coba.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if output.stat().st_size == 0:
                writer.writerow([
                    "waktu", "target", "model", "prediksi",
                    "keyakinan", "benar", "ms",
                ])
            now = datetime.now().isoformat(timespec="seconds")
            for row in results:
                writer.writerow([
                    now, target, row["model"], row["prediksi"],
                    row["keyakinan"], row["benar"], row["ms"],
                ])
        status_slot.success(f"Hasil tersimpan di {output}")


if __name__ == "__main__":
    main()

"""Real-time BISINDO demo with raw-frame and keypoint branches side by side."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv
import json
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import yaml

from src.data.extract_frames import hand_crop
from src.data.video_io import crop_square
from src.models.factory import ALL_MODELS, MODALITY, build_model

st.set_page_config(page_title="Pengenalan BISINDO", layout="wide")


def load_config() -> dict:
    with Path("configs/data.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_checkpoint(config: dict, name: str, device: torch.device, num_classes: int):
    final_path = Path(config["paths"]["results"]) / "final" / f"{name}.pth"
    path = final_path
    if not path.exists():
        candidates = sorted(
            (Path(config["paths"]["results"]) / name).glob("*/seed_*/best.pth")
        )
        if not candidates:
            st.warning(f"Belum ada checkpoint untuk {name}.")
            return None
        path = candidates[0]
        st.info(f"Memakai checkpoint sementara: {path}")
    model = build_model(name, num_classes).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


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


def build_frame_tensor(
    frames: list[np.ndarray], boxes: list[np.ndarray], size: int
) -> torch.Tensor:
    crops = [
        hand_crop(frame, box, size) if box is not None else crop_square(frame, size)
        for frame, box in zip(frames, boxes)
    ]
    stack = np.stack(crops).astype(np.float32) / 255.0
    tensor = torch.from_numpy(stack).permute(0, 3, 1, 2).contiguous()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def build_keypoint_tensor(records: list[tuple[np.ndarray, np.ndarray]]) -> torch.Tensor:
    xyz = np.stack([record[0] for record in records])
    mask = np.stack([record[1] for record in records]).astype(np.float32)
    velocity = np.zeros_like(xyz)
    velocity[1:] = xyz[1:] - xyz[:-1]
    features = np.concatenate([xyz, velocity, mask[..., None]], axis=-1)
    return torch.from_numpy(features).float().unsqueeze(0)


@torch.no_grad()
def model_probability(model, tensor: torch.Tensor, name: str, num_classes: int) -> np.ndarray:
    logits = model(tensor.to(model.device))
    if name == "bilstm_ctc":
        scores = F.softmax(logits.float(), dim=-1)
        scores = scores[:, :, :num_classes].sum(dim=0)
    else:
        scores = F.softmax(logits.float(), dim=-1)
    return scores.squeeze(0).cpu().numpy()


def speak(text: str) -> None:
    escaped = json.dumps(text)
    html = f"""
    <script>
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance({escaped}));
    </script>
    """
    st.components.v1.html(html, height=0)


def main() -> None:
    config = load_config()
    classes = config["classes"]
    num_classes = len(classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    st.title("Pengenalan BISINDO secara Real-Time")
    st.write(
        "Dua representasi ditampilkan bersamaan. Gunakan model terbaik dari masing-masing cabang."
    )

    with st.sidebar:
        raw_model = st.selectbox("Model raw frame", ALL_MODELS[:3], index=0)
        kp_model = st.selectbox("Model keypoint", ALL_MODELS[3:], index=0)
        weight = st.slider("Bobot model raw frame", 0.0, 1.0, 0.5, 0.05)
        smoothing = st.slider("Jumlah prediksi untuk voting", 1, 9, 5, 1)
        running = st.checkbox("Aktifkan kamera", value=False, key="camera")

    if "history" not in st.session_state:
        st.session_state.history = deque(maxlen=smoothing)
    st.session_state.history = deque(
        list(st.session_state.history)[-smoothing:], maxlen=smoothing
    )

    raw_model_obj = load_checkpoint(config, raw_model, device, num_classes)
    kp_model_obj = load_checkpoint(config, kp_model, device, num_classes)
    for model in (raw_model_obj, kp_model_obj):
        if model is not None:
            model.device = device

    video_slot = st.empty()
    text_slot = st.empty()
    detail_slot = st.empty()

    if not running:
        st.info("Centang Aktifkan kamera untuk mulai.")
        return

    capture = cv2.VideoCapture(0)
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    frames: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    keypoints: list[tuple[np.ndarray, np.ndarray]] = []
    frame_count = config["num_frames"]
    size = config["image_size"]

    try:
        while st.session_state.get("camera", running):
            ok, frame = capture.read()
            if not ok:
                st.warning("Kamera tidak terbaca.")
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
                    overlay, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS
                )

            overlay_text = "Menunggu 16 frame..."
            if len(frames) == frame_count and raw_model_obj and kp_model_obj:
                raw_probs = model_probability(
                    raw_model_obj,
                    build_frame_tensor(frames, boxes, size),
                    raw_model,
                    num_classes,
                )
                kp_probs = model_probability(
                    kp_model_obj,
                    build_keypoint_tensor(keypoints),
                    kp_model,
                    num_classes,
                )
                fused = weight * raw_probs + (1.0 - weight) * kp_probs
                prediction = int(fused.argmax())
                st.session_state.history.append(prediction)
                counts = np.bincount(
                    list(st.session_state.history), minlength=num_classes
                )
                stable = int(counts.argmax())
                confidence = float(fused[stable])
                overlay_text = (
                    f"Prediksi: {classes[stable]} ({confidence:.2f})  "
                    f"Raw: {classes[int(raw_probs.argmax())]}  "
                    f"KP: {classes[int(kp_probs.argmax())]}"
                )
                text_slot.markdown(
                    f"### Prediksi: **{classes[stable]}**  \n"
                    f"Tingkat keyakinan: {confidence:.2f}"
                )
                detail_slot.write(
                    f"Raw frame: {classes[int(raw_probs.argmax())]} | "
                    f"Keypoint: {classes[int(kp_probs.argmax())]}"
                )
                if st.button("Bunyikan hasil", key=f"speak_{stable}_{len(st.session_state.history)}"):
                    speak(classes[stable])

            mirrored = cv2.flip(overlay, 1)
            cv2.putText(
                mirrored, overlay_text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
            )
            video_slot.image(
                mirrored, channels="BGR", use_container_width=True
            )
            time.sleep(0.03)
    finally:
        capture.release()
        hands.close()


if __name__ == "__main__":
    main()

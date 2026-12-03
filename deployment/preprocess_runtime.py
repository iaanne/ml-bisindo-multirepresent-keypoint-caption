"""Preprocessing real-time — HARUS identik dengan Section 3 notebook."""
import cv2
import numpy as np
import torch

from config import PREPROC, MAX_FRAMES, IMG_SIZE, HAND_DIM

MEAN = np.array(PREPROC.get("imagenet_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
STD = np.array(PREPROC.get("imagenet_std", [0.229, 0.224, 0.225]), dtype=np.float32)
FLIP_WEBCAM = bool(PREPROC.get("flip_webcam", False))
PAD = float(PREPROC.get("hand_crop", {}).get("pad", 0.25))
MIN_BBOX = float(PREPROC.get("hand_crop", {}).get("min_bbox_px", 96))
USE_CROP = bool(PREPROC.get("hand_crop", {}).get("enabled", True))
EPS = 1e-6


class HandExtractor:
    """MediaPipe wrapper: menghasilkan pose 126-dim + bbox dalam piksel IMG_SIZE."""

    def __init__(self):
        import mediapipe as mp

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5
        )

    def close(self):
        self.hands.close()

    @staticmethod
    def canonical_frame(frame):
        if FLIP_WEBCAM:
            return cv2.flip(frame, 1)
        return frame

    def process(self, frame):
        """frame: BGR uint8. return (pose126|None, bbox|None, n_hands)."""
        pose, box, n_hands, _ = self.process_with_landmarks(frame)
        return pose, box, n_hands

    def process_with_landmarks(self, frame):
        """frame: BGR uint8. return (pose126|None, bbox|None, n_hands, landmarks_01)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None, None, 0, []
        slots = np.zeros((2, 21, 3), dtype=np.float32)
        allpts = []
        landmarks_01 = []
        info = res.multi_handedness
        for i, hand in enumerate(res.multi_hand_landmarks):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)
            allpts.append(pts[:, :2])
            landmarks_01.append([[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in hand.landmark])
            label = "Right"
            if info is not None and i < len(info):
                label = info[i].classification[0].label
            slot = 0 if label == "Right" else 1
            wrist = pts[0]
            scale = max(float(np.linalg.norm(pts[9] - wrist)), EPS)
            slots[slot] = (pts - wrist) / scale
        allpts = np.vstack(allpts)
        x1, y1 = allpts.min(axis=0)
        x2, y2 = allpts.max(axis=0)
        span = max(max(x2 - x1, y2 - y1), MIN_BBOX / IMG_SIZE)
        half = span * (0.5 + PAD)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        box = np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)
        box = np.clip(box, 0.0, 1.0) * IMG_SIZE
        return slots.reshape(HAND_DIM), box, len(res.multi_hand_landmarks), landmarks_01


class FrameBuffer:
    """Buffer MAX_FRAMES frame terakhir; sampling merata seperti training."""

    def __init__(self, max_frames=MAX_FRAMES, step=2):
        self.max_frames = max_frames
        self.step = step
        self.items = []  # (frame_bgr, pose126|None, bbox|None)

    def reset(self):
        self.items = []

    def append(self, frame_bgr, pose=None, bbox=None, flip=False):
        frame = cv2.flip(frame_bgr, 1).copy() if flip else frame_bgr.copy()
        if flip and bbox is not None:
            bbox = np.array([IMG_SIZE - bbox[2], bbox[1],
                             IMG_SIZE - bbox[0], bbox[3]], dtype=np.float32)
        self.items.append((frame, pose, bbox))
        if len(self.items) > self.max_frames * self.step:
            self.items = self.items[-self.max_frames * self.step :]

    def ready(self):
        return len(self.items) >= 4

    def _sample(self):
        n = len(self.items)
        if n <= self.max_frames:
            idx = list(range(n)) + [n - 1] * (self.max_frames - n)
        else:
            idx = [int(i * n / self.max_frames) for i in range(self.max_frames)]
        return idx

    def frames_tensor(self):
        tensors = []
        for i in self._sample():
            frame, _, box = self.items[i]
            img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            if USE_CROP and box is not None:
                x1, y1, x2, y2 = [float(v) for v in box]
                if x2 > x1 and y2 > y1:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))  # box sudah dalam skala IMG_SIZE
                    crop = img[int(y1) : int(y2), int(x1) : int(x2)]
                    if crop.size:
                        img = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - MEAN) / STD
            tensors.append(torch.from_numpy(rgb.transpose(2, 0, 1)))
        return torch.stack(tensors).unsqueeze(0).float()  # (1,T,3,H,W)

    def keypoint_tensor(self):
        arr = []
        last = np.zeros(HAND_DIM, dtype=np.float32)
        for i in self._sample():
            pose = self.items[i][1]
            if pose is not None:
                last = pose.astype(np.float32)
            arr.append(last)
        return torch.from_numpy(np.stack(arr)).unsqueeze(0).float()  # (1,T,126)
